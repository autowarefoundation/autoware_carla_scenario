"""The session, mission and readiness state of the gRPC Autoware bridge.

Split out of :mod:`~autoware_carla_scenario.autoware_bridge.grpc_server`,
whose :class:`~autoware_carla_scenario.autoware_bridge.grpc_server.GrpcAutowareBridgeServer`
holds a :class:`BridgeSessionState` and delegates to it: that module imports
grpc and concurrent.futures, and this state never touches either.  It is what the server's module docstring
describes -- the mission served by ``GetMission`` and its version, the
session each :meth:`~BridgeSessionState.new_session` draws, the readiness the
client reports, latched, the newest turn-indicator command and the newest
localization estimate -- behind one
lock, since the RPCs are handled on the server's thread pool while the entity
drives :meth:`~BridgeSessionState.configure` /
:meth:`~BridgeSessionState.is_ready` from the tick loop.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Sequence
from typing import Optional

from .base import BridgePose, LocalizationReport

# The gRPC server's logger: the messages these log were its own.
logger = logging.getLogger("autoware_carla_scenario.autoware_bridge.grpc_server")

#: How far, in simulated seconds, a localization estimate's stamp may go back
#: and still be a report the thread pool took out of order rather than a
#: simulation that restarted (:meth:`BridgeSessionState.record_localization`):
#: the client reports one estimate at a time, a few hundredths apart.
_RESTART_S = 1.0

#: A mission: the initial pose, the goal and the waypoints, in order.  The
#: waypoints are a list the state alone holds and never changes: every
#: configure() and reroute() makes a new mission.
Mission = tuple[BridgePose, BridgePose, list[BridgePose]]


class BridgeSessionState:
    """The gRPC bridge's mission, session and readiness, behind one lock.

    Starts as the server did before its first :meth:`new_session`: no
    mission, no session (an empty ``session_id``), not ready, no client yet.
    """

    _lock: threading.Lock
    _mission: Optional[Mission]
    _mission_version: int
    _session_id: str
    _stale_sessions_warned: set[str]
    _ready: bool
    _contacted: bool
    _last_mission_poll: Optional[float]
    _turn_indicators: Optional[int]
    _localization: Optional[LocalizationReport]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mission = None
        #: Bumped by every configure() and reroute(); never reset, so a version
        #: is never handed out twice by one bridge, even across a restart.
        self._mission_version = 0
        #: Drawn afresh by every new_session(); empty before the first.
        self._session_id = ""
        #: The other sessions a refused ReportReadiness named in this session,
        #: each warned about once; cleared by every new_session().
        self._stale_sessions_warned = set()
        self._ready = False
        self._contacted = False
        #: time.monotonic() of the newest GetMission; None before the first.
        self._last_mission_poll = None
        #: The newest turn-indicator command not yet taken.
        self._turn_indicators = None
        #: The newest localization estimate reported, by its stamp.
        self._localization = None

    def new_session(self) -> None:
        """Begin a new bridge session: a new ``session_id``, no mission, not
        ready, no client yet.  The mission version carries on."""
        with self._lock:
            self._session_id = uuid.uuid4().hex
            self._stale_sessions_warned = set()
            self._mission = None
            self._ready = False
            self._contacted = False
            self._last_mission_poll = None
            self._turn_indicators = None
            self._localization = None

    @property
    def session_id(self) -> str:
        """The current session's id; empty before the first :meth:`new_session`."""
        return self._session_id

    @session_id.setter
    def session_id(self, value: str) -> None:
        self._session_id = value

    @property
    def client_connected(self) -> bool:
        """Whether the client has reported its readiness yet, ready or not."""
        with self._lock:
            return self._contacted

    def seconds_since_mission_poll(self) -> Optional[float]:
        """Seconds since the newest ``GetMission``; ``None`` before the first."""
        with self._lock:
            last = self._last_mission_poll
        if last is None:
            return None
        return time.monotonic() - last

    def poll_mission(self) -> tuple[Optional[Mission], int, str]:
        """What a ``GetMission`` serves: the mission (``None`` before
        :meth:`configure`), its version and the session's id.  The poll's
        time is kept (:meth:`seconds_since_mission_poll`)."""
        with self._lock:
            mission = self._mission
            version = self._mission_version
            session_id = self._session_id
            self._last_mission_poll = time.monotonic()
        return mission, version, session_id

    def record_readiness(self, ready: bool, session_id: str = "") -> Optional[str]:
        """Latch the readiness the client reported: once ready, stay ready.

        A report carrying another session's ``session_id`` is refused -- neither
        readiness nor contact: a client that outlives a session (a node started
        by hand) can still report for the last session's mission after
        :meth:`new_session` has begun the next, when its ``GetMission`` failed
        in the gap (#2715).  The servicer fails that RPC with
        ``FAILED_PRECONDITION``, so the client does not take it as reported: it
        reports again, and polls the mission, on its next tick, where it meets
        this session.  It is warned about once per session it names.  An empty
        ``session_id`` is a client that predates the field, and is accepted.

        Reporting is order-tolerant: a transient ``ready=False`` arriving after a
        ``True`` (e.g. the Autoware readiness aggregator briefly regressing) must
        not clear a readiness the tick loop may not have observed yet.  The entity
        already treats ``is_ready()`` as sticky, so latching here keeps the two
        sides consistent and robust to report ordering.

        Returns:
            Why the report was refused, for the RPC's status details, or
            ``None`` when it was taken.
        """
        refusal: Optional[str] = None
        warn = False
        first = False
        with self._lock:
            current = self._session_id
            if session_id and session_id != current:
                warn = session_id not in self._stale_sessions_warned
                self._stale_sessions_warned.add(session_id)
                refusal = (
                    f"ReportReadiness for bridge session {session_id}, but this "
                    f"is session {current}: poll GetMission for its mission"
                )
            else:
                first = not self._contacted
                self._contacted = True
                if self._ready:
                    return None
                self._ready = ready
        if refusal is not None:
            if warn:
                logger.warning("Refused a stale report: %s", refusal)
            return refusal
        if ready:
            logger.info("Autoware reported ready via ReportReadiness")
        elif first:
            logger.info(
                "Autoware reported in via ReportReadiness (localized, not ready yet)"
            )
        return None

    def record_turn_indicators(self, command: int) -> None:
        """Keep the newest turn-indicator command for the tick loop to take.

        Not contact (:attr:`client_connected`): Autoware's control publishes
        the command before the AD API is up.
        """
        with self._lock:
            self._turn_indicators = command

    def record_localization(self, stamp_s: float, pose: BridgePose) -> None:
        """Keep *pose*, stamped *stamp_s*, unless a newer estimate is kept.

        The RPCs are handled on a thread pool, so two reports can land out of
        order: the one with the later stamp wins.  One stamped more than
        :data:`_RESTART_S` before the one kept is a simulation that restarted
        -- it is on the new world's clock, or the one kept was on the last
        world's -- and replaces it, as the client reports it at once: kept, the stale one
        would hold off every estimate of the run until its clock caught up
        (#3193).  Not contact (:attr:`client_connected`), as the turn
        indicators are not.
        """
        with self._lock:
            held = self._localization
            if held is not None and held.stamp_s - _RESTART_S <= stamp_s < held.stamp_s:
                return
            self._localization = LocalizationReport(stamp_s, pose)

    def latest_localization(self) -> Optional[LocalizationReport]:
        """The newest localization estimate reported, or ``None``."""
        with self._lock:
            return self._localization

    def configure(
        self,
        initial_pose: BridgePose,
        goal: BridgePose,
        waypoints: Optional[Sequence[BridgePose]] = None,
    ) -> None:
        """Serve *initial_pose*, *goal* and *waypoints* as the next mission version."""
        with self._lock:
            self._mission = (
                initial_pose,
                goal,
                list(waypoints) if waypoints is not None else [],
            )
            self._mission_version += 1
            count, version = len(self._mission[2]), self._mission_version
        logger.info(
            "AutowareBridge mission %d configured (%d waypoint(s)); "
            "awaiting Autoware readiness",
            version,
            count,
        )

    def reroute(
        self,
        goal: BridgePose,
        waypoints: Optional[Sequence[BridgePose]] = None,
    ) -> None:
        """Serve a new goal and waypoints as the next mission version.

        The initial pose stays the one :meth:`configure` was given.

        Raises:
            RuntimeError: If no mission was configured to re-route.
        """
        with self._lock:
            if self._mission is None:
                raise RuntimeError(
                    "AutowareBridge.reroute() before configure(): there is no "
                    "mission to re-route"
                )
            self._mission = (
                self._mission[0],
                goal,
                list(waypoints) if waypoints is not None else [],
            )
            self._mission_version += 1
            count, version = len(self._mission[2]), self._mission_version
        logger.info(
            "AutowareBridge mission %d: re-routed (%d waypoint(s))", version, count
        )

    def is_ready(self) -> bool:
        """Whether the client has reported ready in this session (latched)."""
        with self._lock:
            return self._ready

    def take_turn_indicators(self) -> Optional[int]:
        """The newest turn-indicator command since the last call, or ``None``."""
        with self._lock:
            command = self._turn_indicators
            self._turn_indicators = None
        return command
