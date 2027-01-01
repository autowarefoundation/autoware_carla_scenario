"""Ego vehicle driven by ECUs under test, through the resident HILS bridge.

``scenario-hils`` stays up on the HILS PC (docs/hils.md); a run with
``ego.entity=hils`` connects to it for each scenario
(:mod:`~autoware_carla_scenario.hils.protocol`):

* :meth:`HilsEgoEntity.spawn` reaches the bridge, and has its greeting, before
  the ego's actor exists: a bridge with a run connected leaves the ego
  appearing alone rather than start a scenario of its own on it (#4437);
* :meth:`HilsEgoEntity.on_scenario_start` tells the bridge the scenario starts
  and which actor the ego is; the bridge starts the ECUs' periodic inputs,
  runs its ``scenario_start`` steps and then attaches its sensors.  The runner
  ticks the world meanwhile, holding every vehicle still, until the bridge
  answers ``ready`` (:attr:`HilsEgoEntity.is_initialized`) -- or fails the
  run when it reports an error or does not answer within ``ready_timeout_s``;
* every tick, :meth:`HilsEgoEntity.on_tick` applies the ECUs' latest command
  (CARLA's ``VehicleControl``, or ``VehicleAckermannControl``), which the
  bridge forwards whenever an ECU sends one.  A command older than
  ``stale_s`` (wall clock: the ECUs run in real time) is stale: the ego brakes,
  or holds the last command;
* :meth:`HilsEgoEntity.on_scenario_end` tells the bridge the scenario ends and
  waits for its ``scenario_end`` steps (``end_timeout_s``).

The link needs nothing beyond the standard library: hilspy, the ECUs and their
buses are the bridge's.

With ``hils.config`` the run serves the bridge's configuration itself, tick by
tick (:mod:`~autoware_carla_scenario.hils.embedded`): virtual ECUs need no
HILS PC and no second process.
"""

from __future__ import annotations

import logging
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from ..carla_release import server_is_mini_carla
from ..driver.control_output import server_ackermann_steer
from ..hils.protocol import (
    BRIDGE_FEATURES,
    COMMAND_FIELDS,
    DEFAULT_PORT,
    PROTOCOL_VERSION,
    MAX_TIMEOUT_S,
    LineReader,
    command_value,
    encode,
    format_address,
)
from ..entity_role import EntityRole
from ..number_settings import check_port, is_finite
from ..run_outputs import ECUS_SUFFIX
from ..value_text import shown
from ..server import (
    BACKEND_CARLA,
    BACKEND_IN_PROCESS,
    BACKEND_MINI_CARLA,
    check_backend,
)
from .ego import EgoConfig
from .externally_driven import ExternallyDrivenEgo
from .registry import find_vehicle_entity

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..hils.embedded import EmbeddedLink

logger = logging.getLogger(__name__)

__all__ = ["HilsEgoConfig", "HilsEgoEntity", "find_hils_entity"]

#: What the ego does once the ECUs' command is stale.
ON_STALE_ACTIONS: Tuple[str, ...] = ("brake", "hold")

#: Non-finite command fields are logged the first time and then once in this
#: many (a command comes every ECU cycle).
_NON_FINITE_LOG_EVERY = 100

#: How long a message to the bridge may wait for a bridge that does not read,
#: seconds (the socket's own timeout: the link's reader waits with a select
#: and leaves it alone, #1792).  A send that fails ends the run.
_SEND_TIMEOUT_S = 10.0

#: The gears CARLA's ``VehicleControl`` can hold (a 32-bit int).
_GEAR_MIN = float(-(2**31))
_GEAR_MAX = float(2**31 - 1)


@dataclass(frozen=True)
class HilsEgoConfig:
    """Where the bridge is, and how long to wait for it (the ``hils`` group).

    Attributes:
        config: The bridge's configuration file, for a run that serves its
            devices itself (virtual ECUs, docs/hils.md); ``None`` reaches a
            resident bridge at *host* and *port*, which it leaves unused
            otherwise.  Every time below is then simulated time.
        host, port: The bridge's ``runner.listen`` address; an IPv6 host is
            written with or without brackets (``::1`` or ``[::1]``).
        connect_timeout_s: For the connection and the bridge's greeting.
        ready_timeout_s: For the ``scenario_start`` and ``warmup`` steps
            (wall clock).
        end_timeout_s: For the ``scenario_end`` steps (wall clock).
            The three timeouts are at most
            :data:`~autoware_carla_scenario.hils.protocol.MAX_TIMEOUT_S` (1e6 s).
        stale_s: A command older than this (wall clock) is stale.
        on_stale: ``"brake"`` or ``"hold"`` the last command once stale; before
            any command the ego brakes either way.
    """

    config: Optional[str] = None
    host: str = "localhost"
    port: int = DEFAULT_PORT
    connect_timeout_s: float = 10.0
    ready_timeout_s: float = 60.0
    end_timeout_s: float = 30.0
    stale_s: float = 0.5
    on_stale: str = "brake"

    def __post_init__(self) -> None:
        if self.config is not None and (
            not isinstance(self.config, str) or not self.config.strip()
        ):
            raise ValueError(f"hils.config must be a file path, got {self.config!r}")
        host = self.host
        if not isinstance(host, str):
            # Hydra reads an unquoted ``hils.host=[::1]`` as a list.
            raise ValueError(
                f"hils.host must be a host name or address, got {host!r}; write "
                "an IPv6 address without brackets (hils.host=::1), or quote it "
                "('hils.host=\"[::1]\"')"
            )
        if host.startswith("[") and host.endswith("]") and len(host) > 2:
            # socket.create_connection takes an IPv6 host without brackets.
            object.__setattr__(self, "host", host[1:-1])
        elif "[" in host or "]" in host:
            raise ValueError(
                f"hils.host must be a host name or address, got {host!r}; give "
                "the port as hils.port"
            )
        if not self.host.strip():
            raise ValueError(
                f"hils.host must be a host name or address, got {host!r}; leave "
                "it out (or null) for the default, localhost"
            )
        check_port("hils.port", self.port)
        if self.on_stale not in ON_STALE_ACTIONS:
            raise ValueError(
                f"hils.on_stale must be one of {', '.join(ON_STALE_ACTIONS)}, "
                f"got {self.on_stale!r}"
            )
        # A NaN fails every comparison: a NaN timeout never fires (the run
        # waits for the bridge forever) and a NaN stale_s makes every command
        # stale (the ego brakes the whole run).  Hydra reads ``=nan`` as one.
        for key, seconds in (
            ("connect_timeout_s", self.connect_timeout_s),
            ("ready_timeout_s", self.ready_timeout_s),
            ("end_timeout_s", self.end_timeout_s),
            ("stale_s", self.stale_s),
        ):
            # A bool is an int to Python (``stale_s: true`` was 1 s) and
            # math.isfinite() of a str or None names no key (#2170), nor of an
            # int too large for a float (10**400, #4574).
            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, (int, float))
                or not is_finite(seconds)
                or seconds <= 0.0
            ):
                raise ValueError(
                    f"hils.{key} must be a positive, finite number of seconds, "
                    f"got {shown(seconds)}"
                )
            if key != "stale_s" and seconds > MAX_TIMEOUT_S:
                # The connection's and the link reader's select take no
                # longer: epoll refuses ~2.1e6 s with an OverflowError, which
                # crashed spawn() or escaped on_scenario_end (#4474).
                raise ValueError(
                    f"hils.{key} must be at most 1e6 seconds (the longest wait "
                    f"a select takes), got {seconds!r}"
                )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "HilsEgoConfig":
        """The configuration the ``hils`` group's *values* give.

        A null setting is the default, as everywhere in the configuration
        (#2143): ``hils.port: null`` is the default port.

        Raises:
            ValueError: A key is not one of the configuration's, or a value is
                out of range.
        """
        known = cls.__dataclass_fields__
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(
                f"unknown hils setting(s) {', '.join(unknown)}; "
                f"expected {', '.join(known)}"
            )
        return cls(**{key: value for key, value in values.items() if value is not None})


class HilsEgoEntity(ExternallyDrivenEgo):
    """Ego vehicle whose command comes from ECUs, through the HILS bridge.

    Args:
        config: Where the bridge is.  ``None`` uses the defaults.
        episode_name: The scenario's name, which the bridge logs.
        server_backend: The configured ``server.backend``, whose Ackermann
            steering convention applies until the connected server is
            identified (``server_is_mini_carla``), for ``ackermann`` mode.
    """

    stack_name: str = "HILS"

    _config: HilsEgoConfig
    _episode_name: str
    #: Whether ``server.backend`` is mini-carla's, in a process or in this
    #: interpreter: its Ackermann steering is positive left.
    _configured_mini_carla: bool
    _sock: Union[socket.socket, "EmbeddedLink", None]
    _reader: Union[LineReader, "EmbeddedLink", None]
    #: The bridge the run serves itself (``hils.config``), while it is open.
    _embedded: Optional["EmbeddedLink"]
    _output_stem: Optional[Path]
    #: What the bridge serves beyond protocol 1's first messages.
    _features: FrozenSet[str]
    #: What :meth:`received` watches, and what came of it, by watch id.
    _watches: Dict[Tuple[Optional[str], str], str]
    _received: Dict[str, Dict[str, Any]]
    #: Why the link opened at :meth:`spawn` could not be, until
    #: :meth:`on_scenario_start` ends the run with it.
    _link_error: Optional[str]
    #: What the bridge sent after its greeting, for :meth:`on_scenario_start`.
    _greeting: List[Dict[str, Any]]
    #: Whether this scenario's ``start`` went to the bridge.
    _started: bool
    _ready: bool
    _start_sent: float
    _command: Optional[Tuple[str, Dict[str, float]]]
    _command_at: float
    _stale: bool
    _cuts: int
    _dropped: int

    def __init__(
        self,
        config: Optional[HilsEgoConfig] = None,
        episode_name: str = "",
        *,
        server_backend: str = BACKEND_CARLA,
    ) -> None:
        super().__init__()
        check_backend(server_backend)
        self._configured_mini_carla = server_backend in (
            BACKEND_MINI_CARLA,
            BACKEND_IN_PROCESS,
        )
        self._config = config if config is not None else HilsEgoConfig()
        self._episode_name = episode_name
        self._sock = None
        self._reader = None
        self._embedded = None
        self._output_stem = None
        self._features = frozenset()
        self._watches = {}
        self._received = {}
        self._link_error = None
        self._greeting = []
        self._started = False
        self._ready = False
        self._start_sent = 0.0
        self._command = None
        self._command_at = 0.0
        self._stale = False
        #: Numbers the cuts asked of the bridge (:meth:`disconnect`).
        self._cuts = 0
        #: Non-finite command fields dropped so far (the log's rate limit).
        self._dropped = 0

    @property
    def config(self) -> HilsEgoConfig:
        """Return the settings."""
        return self._config

    @property
    def is_initialized(self) -> bool:
        """Whether the bridge has initialized the ECUs (``ready``)."""
        return self._ready

    @property
    def command(self) -> Optional[Tuple[str, Dict[str, float]]]:
        """The ECUs' latest command: ``(mode, fields)``, or ``None`` before any."""
        return self._command

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def set_output_stem(self, stem: Path) -> None:
        self._output_stem = stem

    def _now(self) -> float:
        """Now, seconds, for the timeouts and a command's age: simulated time
        when the run serves the bridge itself, else the wall clock's."""
        embedded = self._embedded
        return time.monotonic() if embedded is None else embedded.bridge.now

    def spawn(self, world: "carla.World", config: EgoConfig) -> "carla.Actor":
        """Reach the bridge, then spawn the ego vehicle.

        The link is opened, and the bridge's greeting read, before the actor
        exists: the bridge then knows a run is connected when the ego first
        appears in a tick, and leaves the ECUs idle until this run's
        ``start`` (:meth:`on_scenario_start`) rather than start a scenario
        of its own on the ego and restart it once the ``start`` comes
        (#4437).  A bridge that cannot be reached does not stop the spawn:
        :meth:`on_scenario_start` ends the run with the reason, as it did
        when it reached the bridge itself.

        Raises:
            ValueError, RuntimeError: As :meth:`EgoVehicle.spawn`; the link
                is closed first.
        """
        # An actor an earlier spawn left goes first, with its link (one that
        # was never started): EgoVehicle.spawn() would destroy() it after
        # the new link is open, and close that.
        if self._vehicle is not None:
            self.destroy()
        self._close()
        self._started = False
        self._link_error = self._open_link()
        try:
            return super().spawn(world, config)
        except BaseException:
            self._close()
            raise

    def on_scenario_start(self, world: "carla.World") -> None:
        """Tell the bridge the scenario starts, on the link :meth:`spawn`
        opened (reaching the bridge now when it opened none: an actor this
        entity did not spawn, or a link the last scenario closed).

        Readiness is awaited in ticks (:attr:`is_initialized`); a bridge that
        cannot be reached ends the run (:attr:`termination_requested`).

        Raises:
            RuntimeError: If the ego actor has not been spawned yet.
        """
        actor = self.actor
        if actor is None:
            raise RuntimeError("HilsEgoEntity.on_scenario_start called before spawn()")
        self._reset_termination()
        self._ready = False
        self._command = None
        self._command_at = 0.0
        self._stale = False
        # The bridge restores every cut at the scenario's end: number afresh.
        self._cuts = 0
        self._watches = {}
        self._received = {}
        self._dropped = 0
        self._started = False
        error, self._link_error = self._link_error, None
        if error is None and self._sock is None:
            error = self._open_link()
        if error is not None:
            self._terminate(error)
            return
        if self._embedded is not None:
            self._embedded.bridge.set_world(world)
        greeting, self._greeting = self._greeting, []
        self._handle(greeting)
        if self.termination_requested:
            return
        # Taken before the send: a bridge the run serves itself runs the
        # scenario_start steps inside it, on the clock ready_timeout_s counts.
        sent_at = self._now()
        if not self._send(
            {"type": "start", "scenario": self._episode_name, "ego_id": int(actor.id)}
        ):
            return
        self._started = True
        self._start_sent = sent_at
        logger.info("Waiting for %s to initialize the ECUs", self._bridge_name)

    @property
    def _bridge_name(self) -> str:
        cfg = self._config
        if cfg.config is not None:
            return f"the run's own HILS bridge ({cfg.config})"
        return f"the HILS bridge at {format_address(cfg.host, cfg.port)}"

    def _open_link(self) -> Optional[str]:
        """Connect to the bridge and read its greeting
        (``hils.connect_timeout_s`` for each); why that failed, else ``None``.

        A link that fails is closed.  What came after the greeting waits in
        :attr:`_greeting`.
        """
        cfg = self._config
        self._greeting = []
        if cfg.config is not None:
            return self._open_embedded(cfg.config)
        try:
            sock = socket.create_connection(
                (cfg.host, cfg.port), timeout=cfg.connect_timeout_s
            )
        except OSError as exc:
            return (
                f"The HILS bridge at {format_address(cfg.host, cfg.port)} cannot be "
                f"reached ({exc}); "
                "is scenario-hils running?"
            )
        sock.settimeout(_SEND_TIMEOUT_S)
        self._sock = sock
        self._reader = LineReader(sock)
        try:
            hello = self._reader.read(timeout=cfg.connect_timeout_s)
        except (OSError, ValueError) as exc:
            self._close()
            return f"The HILS bridge's greeting was broken ({exc})"
        if not hello or hello[0].get("type") != "hello":
            self._close()
            return (
                f"The HILS bridge at {format_address(cfg.host, cfg.port)} did not "
                f"greet within "
                f"{cfg.connect_timeout_s:g} s (another run connected?)"
            )
        protocol = hello[0].get("protocol")
        if protocol != PROTOCOL_VERSION:
            self._close()
            return (
                f"The HILS bridge speaks protocol {protocol}, this run "
                f"{PROTOCOL_VERSION}: update one of them"
            )
        self._features = frozenset(map(str, hello[0].get("features") or ()))
        self._greeting = list(hello[1:])
        return None

    def _open_embedded(self, path: str) -> Optional[str]:
        """Open the bridge the run serves itself; why that failed, else
        ``None``."""
        from ..canvas import CanvasUnavailableError  # noqa: PLC0415
        from ..hils.bridge import (  # noqa: PLC0415
            HilsOpenError,
            HilsStepError,
            HilsUnavailableError,
        )
        from ..hils.config import HilsConfigError  # noqa: PLC0415
        from ..hils.embedded import (  # noqa: PLC0415
            EmbeddedLink,
            load_embedded_config,
        )

        stem = self._output_stem
        try:
            link = EmbeddedLink(
                load_embedded_config(path),
                None if stem is None else stem.with_name(stem.name + ECUS_SUFFIX),
            )
        except (
            CanvasUnavailableError,
            HilsConfigError,
            HilsOpenError,
            HilsStepError,
            HilsUnavailableError,
            OSError,
        ) as exc:
            return f"The HILS devices of {path} cannot be served ({exc})"
        self._sock = self._reader = self._embedded = link
        self._features = frozenset(BRIDGE_FEATURES)
        self._greeting = link.read()[1:]
        return None

    def destroy(self) -> None:
        """Destroy (or let go of) the ego, then close the link to the bridge
        (a scenario's that never started, :meth:`on_scenario_end`)."""
        try:
            super().destroy()
        finally:
            self._close()

    def on_tick(self, world: "carla.World", elapsed: float) -> None:
        """Take what the bridge sent, and apply the ECUs' command once ready."""
        actor = self.actor
        if actor is None or self._reader is None or self.termination_requested:
            return
        if self._embedded is not None:
            self._embedded.serve()
        if not self._drain():
            return
        if not self._ready:
            waited = self._now() - self._start_sent
            if waited > self._config.ready_timeout_s:
                self._fail(
                    "The HILS bridge did not initialize the ECUs within "
                    f"{self._config.ready_timeout_s:.0f} s"
                )
            return
        self._apply(actor)

    def on_scenario_end(self, world: "carla.World") -> None:
        """Tell the bridge the scenario ends and wait for its ``scenario_end``
        steps.  A failure is logged rather than raised.

        A scenario that never started (the run failed between :meth:`spawn`
        and :meth:`on_scenario_start`) sends no ``end``: there is nothing of
        its own to end, and an ``end`` would end whatever else the bridge
        runs.  Its link stays open until :meth:`destroy`, so that the
        bridge, which takes an ego appearing with no run connected for a
        scenario of its own, does not take this one for it."""
        reader = self._reader
        started, self._started = self._started, False
        if not started and reader is not None and not reader.closed:
            return
        # A bridge the run serves itself runs the scenario_end steps inside
        # the send: end_timeout_s stops them there, in simulated time.
        embedded = self._embedded if started else None
        if embedded is not None:
            embedded.bridge.deadline = self._now() + self._config.end_timeout_s
            embedded.bridge.overran = False
        try:
            sent = (
                started
                and reader is not None
                and not reader.closed
                and self._send({"type": "end"})
            )
        finally:
            if embedded is not None:
                embedded.bridge.deadline = None
        if sent and reader is not None:
            overran = embedded is not None and embedded.bridge.overran
            deadline = time.monotonic() + self._config.end_timeout_s
            ended = False
            while not ended and not reader.closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or overran:
                    logger.warning(
                        "The HILS bridge did not finalize the ECUs within %.0f s",
                        self._config.end_timeout_s,
                    )
                    break
                try:
                    messages = reader.read(timeout=remaining)
                except (OSError, ValueError):
                    break
                ended = any(m.get("type") == "ended" for m in messages)
            if ended:
                logger.info("The HILS bridge finalized the ECUs")
        self._close()

    def disconnect(
        self,
        device: Optional[str] = None,
        messages: Optional[Sequence[str]] = None,
        direction: str = "both",
    ) -> Optional[str]:
        """Have the bridge stop data between it and the ECUs (fault injection)
        until :meth:`reconnect` with the id this returns, or the scenario's end.

        :class:`~autoware_carla_scenario.actions.CommunicationLossAction` is
        the way a scenario says so.  Cuts add up on the bridge.

        Args:
            device: The bridge's device, by name; ``None`` for every device.
            messages: The names of the messages to stop (a ``str`` is one
                name); ``None`` for everything the device carries.
            direction: One of :data:`~autoware_carla_scenario.hils.protocol.LINK_DIRECTIONS`.

        Returns:
            The cut's id, or ``None`` when the request did not go to the bridge
            (before the scenario's ``start`` went to it, or once the link to
            it failed).  A device the bridge does not have ends the run, as
            its other errors do.
        """
        if self._sock is None or not self._started or self.termination_requested:
            # Nor before the scenario's start (an init action's cut): the
            # link spawn() opened has no scenario on the bridge to cut yet.
            logger.warning(
                "The HILS bridge is not connected; the data of %s is not stopped",
                "every device" if device is None else repr(device),
            )
            return None
        if isinstance(messages, str):
            # One name, not its letters (#4474).
            messages = [messages]
        self._cuts += 1
        cut_id = str(self._cuts)
        message = {
            "type": "disconnect",
            "id": cut_id,
            "device": device,
            "messages": None if messages is None else list(messages),
            "direction": direction,
        }
        return cut_id if self._send(message) else None

    def reconnect(self, cut_id: str) -> bool:
        """Have the bridge carry the data the cut *cut_id* stopped again.

        Returns:
            Whether the request went to the bridge (when it did not, the
            bridge restores everything at the scenario's end); never before
            the scenario's ``start``.
        """
        return (
            self._started
            and not self.termination_requested
            and self._send({"type": "reconnect", "id": cut_id})
        )

    def send_message(
        self, message: str, fields: Mapping[str, Any], device: Optional[str] = None
    ) -> bool:
        """Have the bridge send an ECU *message* with *fields* once.

        :class:`~autoware_carla_scenario.actions.EcuSendAction` is the way a
        scenario says so.  A message, field or device there is none of ends
        the run, as the bridge's other errors do.

        Args:
            message: The message's name in the device's codec; on a device of
                virtual ECUs, the ECU, whose inputs and parameters *fields* set.
            fields: The fields' values: numbers, booleans or text.
            device: The bridge's device; ``None`` for the one whose virtual
                ECU *message* is.

        Returns:
            Whether the request went to the bridge (never before the
            scenario's ``start``).
        """
        return self._request(
            "send", {"device": device, "name": message, "fields": dict(fields)}
        )

    def received(
        self, message: str, device: Optional[str] = None
    ) -> Optional[Mapping[str, Any]]:
        """The newest fields of an ECU's *message* this scenario, or every
        variable of the virtual ECU *message*; *device* as
        :meth:`send_message`'s.

        The first call asks the bridge to report it, which it then does on
        every tick: ``None`` until it has.
        """
        key = (device, message)
        watch_id = self._watches.get(key)
        if watch_id is None:
            watch_id = str(len(self._watches) + 1)
            if not self._request(
                "watch", {"id": watch_id, "device": device, "name": message}
            ):
                return None
            self._watches[key] = watch_id
        return self._received.get(watch_id)

    def _request(self, kind: str, message: Mapping[str, Any]) -> bool:
        """Send a *kind* of message a bridge may be too old for; whether it
        went."""
        if self._sock is None or not self._started or self.termination_requested:
            return False
        if kind not in self._features:
            self._fail(
                f"The HILS bridge is too old to serve a {kind!r} request: update "
                "autoware-carla-scenario where scenario-hils runs"
            )
            return False
        return self._send({"type": kind, **message})

    # ------------------------------------------------------------------
    # The link
    # ------------------------------------------------------------------

    def _drain(self) -> bool:
        """Take what the bridge sent, without waiting: the run's one read of
        the link while a scenario runs.

        A command's age (``stale_s``) is measured from this read, the moment
        the run learns of it, not from when it reached the socket: the runner
        has no hook for an entity before ``world.tick()``, so a command that
        arrived during the tick (or during the paced wait and the run's work
        since the last read) counts as up to one tick younger than it is
        (#2444; docs/hils.md).  A hook that read before the tick would only
        narrow that by the run's work, not by the tick itself.

        Returns:
            Whether the link is still up (a failure ends the run).
        """
        reader = self._reader
        if reader is None:
            return False
        try:
            messages = reader.read(timeout=0.0)
        except (OSError, ValueError) as exc:
            self._fail(f"The HILS bridge's link failed ({exc})")
            return False
        self._handle(messages, self._now())
        if self.termination_requested:
            return False
        if reader.closed:
            self._fail("The HILS bridge closed the link")
            return False
        return True

    def _handle(self, messages: Any, read_at: Optional[float] = None) -> None:
        """The bridge's *messages*, read at *read_at* (:meth:`_now`;
        now when ``None``), which dates the commands among them."""
        for message in messages:
            kind = message.get("type")
            if kind == "ready":
                self._ready = True
                logger.info(
                    "The HILS bridge initialized the ECUs; scenario may proceed"
                )
            elif kind == "error":
                self._fail(f"The HILS bridge: {message.get('message')}")
            elif kind == "command":
                mode = str(message.get("mode"))
                fields = COMMAND_FIELDS.get(mode)
                if fields is None:
                    logger.warning("The HILS bridge sent a %r command; ignored", mode)
                    continue
                self._command = (mode, self._command_fields(message, fields))
                self._command_at = self._now() if read_at is None else read_at
            elif kind == "message":
                fields_seen = message.get("fields")
                if isinstance(fields_seen, dict):
                    self._received[str(message.get("id"))] = fields_seen
            elif kind == "ended":
                pass
            else:
                logger.warning("The HILS bridge sent an unknown message %r", kind)

    def _command_fields(
        self, message: Mapping[str, Any], fields: Mapping[str, str]
    ) -> Dict[str, float]:
        """A command message's numeric *fields*.

        A field that is not a number is left out, and so is a non-finite one
        (NaN, an infinity: JSON's ``NaN``/``Infinity``) or one too large for
        CARLA's 32-bit floats (:func:`~..hils.wire.command_value`), which
        CARLA must not get: the field takes its default,
        as a missing one does.  Those are logged the first time and then once
        in a hundred."""
        values: Dict[str, float] = {}
        for key, value in message.items():
            if key not in fields or not isinstance(value, (int, float)):
                continue
            number = command_value(value)
            if number is not None:
                values[key] = number
                continue
            if self._dropped % _NON_FINITE_LOG_EVERY == 0:
                logger.warning(
                    "The HILS bridge sent a non-finite or out-of-range %s (%r); "
                    "it takes its default (%d dropped so far)",
                    key,
                    value,
                    self._dropped + 1,
                )
            self._dropped += 1
        return values

    def _send(self, message: Mapping[str, Any]) -> bool:
        # Every send is on the run's thread, as every read is.  One that fails
        # may have written part of its line: the link is closed, never sent on
        # after it.
        sock = self._sock
        if sock is None:
            return False
        try:
            sock.sendall(encode(message))
        except OSError as exc:
            self._fail(f"The HILS bridge's link failed ({exc})")
            return False
        return True

    def _fail(self, reason: str) -> None:
        self._terminate(reason)
        self._close()

    def _close(self) -> None:
        self._greeting = []
        sock, self._sock, self._reader = self._sock, None, None
        self._embedded = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def _apply(self, actor: "carla.Actor") -> None:
        import typesafe_carla.carla as _carla  # noqa: PLC0415

        command = self._command
        fresh = (
            command is not None
            and self._now() - self._command_at <= self._config.stale_s
        )
        if command is not None and fresh != (not self._stale):
            self._stale = not fresh
            if self._stale:
                logger.warning(
                    "The ECUs' command is stale; %s",
                    "holding it" if self._config.on_stale == "hold" else "braking",
                )
            else:
                logger.info("The ECUs' command is fresh again")
        if command is None or (not fresh and self._config.on_stale == "brake"):
            self._send_control(actor, _carla.VehicleControl(brake=1.0))
            return
        mode, fields = command
        if mode == "ackermann":
            self._send_ackermann_control(
                actor,
                _carla.VehicleAckermannControl(
                    # The ECUs' steer is positive right, as UE CARLA's:
                    # the server's convention from positive left.
                    steer=server_ackermann_steer(
                        -fields.get("steer", 0.0),
                        positive_left=server_is_mini_carla(
                            default=self._configured_mini_carla
                        ),
                    ),
                    steer_speed=fields.get("steer_speed", 0.0),
                    # Signed: CARLA's Ackermann controller reverses for a
                    # negative target speed.
                    speed=fields.get("speed", 0.0),
                    acceleration=fields.get("acceleration", 0.0),
                    jerk=fields.get("jerk", 0.0),
                ),
            )
            return
        self._send_control(
            actor,
            _carla.VehicleControl(
                throttle=min(max(fields.get("throttle", 0.0), 0.0), 1.0),
                steer=min(max(fields.get("steer", 0.0), -1.0), 1.0),
                brake=min(max(fields.get("brake", 0.0), 0.0), 1.0),
                hand_brake=fields.get("hand_brake", 0.0) >= 0.5,
                reverse=fields.get("reverse", 0.0) >= 0.5,
                manual_gear_shift=fields.get("manual_gear_shift", 0.0) >= 0.5,
                # CARLA's gear is a 32-bit int: a larger one would raise.
                gear=int(min(max(fields.get("gear", 0.0), _GEAR_MIN), _GEAR_MAX)),
            ),
        )


def find_hils_entity(role_name: Union[EntityRole, str]) -> Optional[HilsEgoEntity]:
    """Return the HILS ego answering to *role_name*, or ``None``.

    :func:`~autoware_carla_scenario.entity.registry.find_vehicle_entity`,
    narrowed to a :class:`HilsEgoEntity`: typed, so the static check follows
    a caller that acts on the HILS ego (docs/typecheck.md).

    Args:
        role_name: The role to look up.

    Returns:
        The HILS ego, or ``None`` when no entity has that role in this run or
        the one that has is not driven through the HILS bridge.
    """
    entity = find_vehicle_entity(role_name)
    return entity if isinstance(entity, HilsEgoEntity) else None
