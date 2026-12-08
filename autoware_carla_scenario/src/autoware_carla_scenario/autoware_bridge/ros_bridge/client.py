"""gRPC client for the scenario library's ``AutowareBridge`` server.

This is the Autoware side of the (deliberately tiny) contract: pull the mission
once it is available (``GetMission``) -- and again later, to follow a re-route --
push a single readiness flag (``ReportReadiness``), and forward Autoware's
turn-indicator command (``ReportTurnIndicators``) and localization estimate
(``ReportLocalization``).  The scenario framework
hosts the server
(:class:`~autoware_carla_scenario.autoware_bridge.grpc_server.GrpcAutowareBridgeServer`);
the ``scenario_bridge`` node (:mod:`.node`) is the client and dials it,
opening an ``insecure_channel`` to its address.  Kept free of ``rclpy`` so it
can be unit tested against an in-process server.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable, Optional

from .._proto import autoware_bridge_pb2 as pb2
from .._proto import autoware_bridge_pb2_grpc as pb2_grpc
import grpc


__all__ = [
    "LocalizationForwarder",
    "Mission",
    "ScenarioBridgeClient",
    "TurnIndicatorForwarder",
]


@dataclass(frozen=True)
class Mission:
    """The scenario's mission, as map-frame ``Pose`` wire messages.

    Attributes:
        initial_pose: Where the ``scenario_bridge`` node initializes
            Autoware's localization (``/api/localization/initialize``).
        goal: Where Autoware plans the route to.
        waypoints: Poses the route must pass through, in order; empty leaves
            the way to the goal to Autoware.
        version: The server's ``mission_version``: a new one within a session
            is a re-route.  0 from a server that predates it, which never
            re-routes.
        session: The server's ``session_id``: a new one is a new scenario, or a
            new attempt of one, whose versions start over.  Empty from a server
            that predates it, which a client takes as the session it had.
    """

    initial_pose: pb2.Pose
    goal: pb2.Pose
    waypoints: tuple[pb2.Pose, ...] = ()
    version: int = 0
    session: str = ""

    def is_new_session_after(self, other: "Mission") -> bool:
        """Whether this mission is a new bridge session's rather than *other*'s.

        Only a session id says so: an empty one (a server that predates it) is
        taken as the session *other* had.
        """
        return bool(self.session) and self.session != other.session


class ScenarioBridgeClient:
    """Talks to the scenario library's ``AutowareBridge`` server.

    Args:
        address: ``host:port`` of the scenario-library server to dial.
        channel: Pre-built channel to use instead of dialling *address*.
            Intended for tests, which run the server in-process.
    """

    def __init__(
        self,
        address: str = "localhost:50052",
        *,
        channel: Optional[grpc.Channel] = None,
    ) -> None:
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(address)
        self._stub = pb2_grpc.AutowareBridgeStub(self._channel)

    def get_mission(self, timeout: Optional[float] = None) -> Optional[Mission]:
        """Return the mission once the scenario has one, else ``None``.

        Non-fatal: while the scenario has not configured a mission yet the server
        answers ``available=False`` and this returns ``None``, so the caller can
        keep polling.

        Args:
            timeout: Per-RPC timeout in seconds.

        Raises:
            grpc.RpcError: If the server cannot be reached.
        """
        response = self._stub.GetMission(pb2.GetMissionRequest(), timeout=timeout)
        if not response.available:
            return None
        return Mission(
            initial_pose=response.initial_pose,
            goal=response.goal,
            waypoints=tuple(response.waypoints),
            version=int(response.mission_version),
            session=str(response.session_id),
        )

    def report_readiness(
        self, ready: bool, timeout: Optional[float] = None, session: str = ""
    ) -> None:
        """Push the readiness flag to the scenario framework.

        Args:
            ready: ``True`` once Autoware is initialized, routed, engaged, driving.
            timeout: Per-RPC timeout in seconds.
            session: The :attr:`Mission.session` this readiness is for.  The
                server refuses a report for a session other than its own, so a
                client that still holds the last session's mission cannot
                latch its readiness for the next (#2715).  Empty, as from a
                client that predates it, is accepted by any session.

        Raises:
            grpc.RpcError: If the server cannot be reached, or
                ``FAILED_PRECONDITION`` if it is in another session than
                *session* (poll :meth:`get_mission` for its mission).
        """
        self._stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=ready, session_id=session),
            timeout=timeout,
        )

    def report_turn_indicators(
        self, command: int, timeout: Optional[float] = None
    ) -> None:
        """Push Autoware's turn-indicator command to the scenario framework.

        Args:
            command: An ``autoware_vehicle_msgs/TurnIndicatorsCommand`` value.
            timeout: Per-RPC timeout in seconds.

        Raises:
            grpc.RpcError: If the server cannot be reached.
        """
        self._stub.ReportTurnIndicators(
            pb2.ReportTurnIndicatorsRequest(command=command), timeout=timeout
        )

    def report_localization(
        self, stamp_s: float, pose: pb2.Pose, timeout: Optional[float] = None
    ) -> None:
        """Push Autoware's localization estimate to the scenario framework.

        Args:
            stamp_s: The estimate's stamp, in seconds of the stack's clock.
            pose: Where Autoware estimates its ``base_link`` is, map frame.
            timeout: Per-RPC timeout in seconds.

        Raises:
            grpc.RpcError: If the server cannot be reached.
        """
        self._stub.ReportLocalization(
            pb2.ReportLocalizationRequest(stamp_s=stamp_s, pose=pose),
            timeout=timeout,
        )

    def close(self) -> None:
        """Close the channel.  Idempotent; a no-op for an injected channel."""
        if self._owns_channel and self._channel is not None:
            self._channel.close()
            self._channel = None  # type: ignore[assignment]


class TurnIndicatorForwarder:
    """Forwards Autoware's turn-indicator command to the scenario.

    Autoware publishes ``TurnIndicatorsCommand`` every control cycle.  A change is
    reported at once; the command in force is reported again every
    ``resend_s``, so a scenario that started over -- a retried attempt, a fresh
    ego, a bridge restarted with nothing kept -- learns it without waiting for
    Autoware to change its mind.  ``NO_COMMAND`` is not forwarded.

    One report at a time: a message arriving while one is in flight is skipped,
    not queued behind it, so a server that stops answering holds one executor
    thread, not one per message.

    Args:
        client: The bridge client to report through.
        timeout: Per-RPC timeout in seconds.
        resend_s: Seconds after which an unchanged command is reported again.
        clock: Monotonic seconds; tests substitute their own.
    """

    #: ``TurnIndicatorsCommand.NO_COMMAND``.
    NO_COMMAND = 0

    def __init__(
        self,
        client: ScenarioBridgeClient,
        timeout: Optional[float],
        *,
        resend_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._resend_s = resend_s
        self._clock = clock
        self._sent: Optional[int] = None
        self._sent_at = 0.0
        self._lock = threading.Lock()

    def observe(self, command: int) -> Optional[bool]:
        """Take one published command.

        Returns:
            ``True`` if it was reported as a change, ``False`` if reported again
            unchanged, ``None`` if nothing was sent.

        Raises:
            grpc.RpcError: If reporting it failed; a later message retries.
        """
        if command == self.NO_COMMAND:
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            now = self._clock()
            changed = command != self._sent
            if not changed and now - self._sent_at < self._resend_s:
                return None
            self._client.report_turn_indicators(command, timeout=self._timeout)
            self._sent, self._sent_at = command, now
            return changed
        finally:
            self._lock.release()


class LocalizationForwarder:
    """Forwards Autoware's localization estimate to the scenario.

    Autoware publishes ``/localization/kinematic_state`` at its EKF's rate
    (50 Hz by default), faster than a scenario ticks.  An estimate is
    reported when its stamp is at least ``period_s`` after the last one
    reported -- simulated time, the stamps', so a world slower than real time
    is sampled as densely as one that keeps up -- and the framework keeps the
    newest.  A stamp that goes back (the simulation restarted) is reported at
    once.

    One report at a time, as :class:`TurnIndicatorForwarder`'s: an estimate
    arriving while one is in flight is skipped, not queued.

    Args:
        client: The bridge client to report through.
        timeout: Per-RPC timeout in seconds.
        period_s: Least stamp interval between two reports; ``0`` reports
            every estimate.
    """

    def __init__(
        self,
        client: ScenarioBridgeClient,
        timeout: Optional[float],
        *,
        period_s: float = 0.05,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._period_s = max(0.0, float(period_s))
        self._sent_stamp: Optional[float] = None
        self._lock = threading.Lock()

    def observe(self, stamp_s: float, pose: pb2.Pose) -> bool:
        """Take one published estimate.

        Returns:
            Whether it was reported.

        Raises:
            grpc.RpcError: If reporting it failed; a later estimate retries.
        """
        if not self._lock.acquire(blocking=False):
            return False
        try:
            last = self._sent_stamp
            if (
                last is not None
                and stamp_s >= last
                and stamp_s - last < self._period_s - 1e-9
            ):
                return False
            self._client.report_localization(stamp_s, pose, timeout=self._timeout)
            self._sent_stamp = stamp_s
            return True
        finally:
            self._lock.release()
