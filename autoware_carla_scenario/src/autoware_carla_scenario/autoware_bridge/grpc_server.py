"""Concrete :class:`AutowareBridge` that hosts the gRPC server.

The scenario library **hosts** this ``AutowareBridge`` gRPC server and the
framework's own ``scenario_bridge`` ROS 2 node
(:mod:`~autoware_carla_scenario.autoware_bridge.ros_bridge.node`) is the
**client** that dials it (see the topology note in
``proto/autoware_bridge/v0/autoware_bridge.proto``).  Because only the client
initiates, the three RPCs are direction-inverted from a "framework pushes" model:

* ``GetMission`` - the client pulls the scenario's mission (initial pose, goal,
  waypoints).  It returns ``available=False`` until :meth:`configure` has been
  called, so the node can start polling before the scenario hands over
  the mission.  Each :meth:`configure` and :meth:`reroute` bumps the response's
  ``mission_version``, which is how the client, still polling once Autoware is
  driving, tells a re-route from the route it already set.  Every response
  carries the ``session_id`` :meth:`start` drew: the versions count within one
  session, and a client that outlives it -- a ``scenario_bridge`` node started
  by hand for a batch -- tells the next scenario's (or attempt's) mission, whose
  version starts over, from a re-route by it.
* ``ReportReadiness`` - the client pushes its readiness once Autoware is
  initialized, routed, engaged, and driving.  The value is latched so
  :meth:`is_ready` can be polled once per world tick by
  :class:`~autoware_carla_scenario.entity.autoware_entity.AutowareEgoEntity`.
  The ``scenario_bridge`` node also reports ``ready=False`` once, as soon as
  Autoware can be routed (localization INITIALIZED), which is how the
  scenario knows the stack has booted.  Each report carries the
  ``session_id`` of the mission it is for; one for another session -- a
  client still holding the last session's mission -- fails with
  ``FAILED_PRECONDITION`` and latches nothing, and an empty one (an older
  client) is accepted.
* ``ReportTurnIndicators`` - the client pushes Autoware's turn-indicator command
  when it changes; :meth:`take_turn_indicators` hands the newest to the entity,
  which lights the ego's indicators.

The stack has reached the bridge (:attr:`client_connected`) once the client
reports its readiness, ready or not, which the ``scenario_bridge`` node first
does once Autoware can be routed: its localization is INITIALIZED (or, when the
node does not initialize localization, the mission planner is up).  Asking for
the mission does not count: the node asks as soon as the AD API is up, which
on an NDT stack is long before its pointcloud map has loaded and localization
can be initialized -- and it has to, since the mission carries the initial
pose localization is initialized at.  Nor does a turn-indicator report:
Autoware's control publishes the command whatever state the AD API is in.
When the client last asked for the mission is kept
(:meth:`seconds_since_mission_poll`), which is how a stack that stopped
answering is told from one that is driving, and how a booting one that has the
mission is told from one that has not reached the bridge at all.

The framework never imports ROS 2 / rclpy: all ROS 2 / Autoware AD API I/O lives
on the client, the ``scenario_bridge`` node, which calls
``/api/localization/initialize`` and ``change_to_autonomous`` itself and runs
the readiness aggregator in-process.  This class only serves the mission and
latches the reported readiness behind a lock, since the RPCs are handled on the
server's thread pool while the entity drives :meth:`configure` / :meth:`is_ready`
from the tick loop.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent import futures
from collections.abc import Sequence
from typing import Optional, Tuple

import grpc

from ._proto import autoware_bridge_pb2 as pb2
from ._proto import autoware_bridge_pb2_grpc as pb2_grpc
from .base import AutowareBridge, AutowareBridgeConfig, BridgePose

logger = logging.getLogger(__name__)

__all__ = ["GrpcAutowareBridgeServer", "server_options"]

#: Maximum gRPC message size the server sends and receives.  The readiness
#: contract is tiny (a few poses and a bool), so 1 MiB is ample.  It is the
#: server's own limit: the ``scenario_bridge`` node's client dials with gRPC's
#: default channel options.
MAX_MESSAGE_BYTES: int = 1 * 1024 * 1024


def server_options() -> list[tuple[str, int]]:
    """Return the gRPC server options used for the bridge server."""
    return [
        ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ]


def _pose_to_proto(pose: BridgePose) -> pb2.Pose:
    """Convert a :class:`BridgePose` to the wire ``Pose`` (both ``wxyz``)."""
    return pb2.Pose(
        position=pb2.Vector3(x=pose.position.x, y=pose.position.y, z=pose.position.z),
        rotation=pb2.Quaternion(
            w=pose.rotation.w,
            x=pose.rotation.x,
            y=pose.rotation.y,
            z=pose.rotation.z,
        ),
    )


class _AutowareBridgeServicer(pb2_grpc.AutowareBridgeServicer):
    """Serves the three RPCs by delegating to the owning bridge (thread-safe)."""

    def __init__(self, bridge: "GrpcAutowareBridgeServer") -> None:
        self._bridge = bridge

    def GetMission(self, request, context):  # noqa: N802, ANN001 - gRPC signature
        return self._bridge._mission_response()

    def ReportReadiness(self, request, context):  # noqa: N802, ANN001 - gRPC signature
        refusal = self._bridge._record_readiness(
            bool(request.ready), str(request.session_id)
        )
        if refusal is not None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, refusal)
        return pb2.ReportReadinessResponse()

    def ReportTurnIndicators(self, request, context):  # noqa: N802, ANN001 - gRPC signature
        self._bridge._record_turn_indicators(int(request.command))
        return pb2.ReportTurnIndicatorsResponse()


class GrpcAutowareBridgeServer(AutowareBridge):
    """Hosts the ``AutowareBridge`` gRPC server for the interface-node client.

    The server starts listening as soon as the instance is constructed, so the
    interface node can begin polling ``GetMission`` before the scenario hands over
    a mission (it just gets ``available=False`` until :meth:`configure`).

    ``autostart=False`` defers the bind to :meth:`start`, which is what a batch
    of scenarios needs: they are all built before the first one runs, and two
    servers cannot hold the same address at once.

    Args:
        config: Connection settings.  ``None`` uses
            :class:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridgeConfig`
            defaults.  Use ``address="localhost:0"`` (or ``host:0``) to bind an
            ephemeral port and read the chosen port from :attr:`port` - handy for
            in-process tests.
        max_workers: Size of the server's RPC thread pool.

    Raises:
        RuntimeError: If the configured address cannot be bound.
    """

    def __init__(
        self,
        config: Optional[AutowareBridgeConfig] = None,
        *,
        # Only one client (the interface node) ever connects, so a small pool is plenty.
        max_workers: int = 4,
        autostart: bool = True,
    ) -> None:
        self._config = config or AutowareBridgeConfig()
        self._lock = threading.Lock()
        self._mission: Optional[
            Tuple[BridgePose, BridgePose, Tuple[BridgePose, ...]]
        ] = None
        #: Bumped by every configure() and reroute(); never reset, so a version
        #: is never handed out twice by one bridge, even across a restart.
        self._mission_version: int = 0
        #: Drawn afresh by every start(); empty before the first.
        self._session_id: str = ""
        #: The other sessions a refused ReportReadiness named in this session,
        #: each warned about once; cleared by every start().
        self._stale_sessions_warned: set[str] = set()
        self._ready: bool = False
        self._contacted: bool = False
        #: time.monotonic() of the newest GetMission; None before the first.
        self._last_mission_poll: Optional[float] = None
        #: The newest turn-indicator command not yet taken.
        self._turn_indicators: Optional[int] = None
        self._closed: bool = False
        self._max_workers = max_workers
        self._server: Optional[grpc.Server] = None
        #: The server's handler pool, which grpc.Server.stop() leaves running.
        self._executor: Optional[futures.ThreadPoolExecutor] = None
        self._port: Optional[int] = None
        if autostart:
            self.start()

    def _new_server(self) -> grpc.Server:
        self._executor = futures.ThreadPoolExecutor(max_workers=self._max_workers)
        server = grpc.server(
            self._executor,
            # so_reuseport=0 disables gRPC's default SO_REUSEPORT so that binding
            # an already-used port fails (returns 0) instead of silently sharing
            # the port with another server and splitting RPCs between them.
            options=[*server_options(), ("grpc.so_reuseport", 0)],
        )
        pb2_grpc.add_AutowareBridgeServicer_to_server(
            _AutowareBridgeServicer(self), server
        )
        return server

    def start(self) -> None:
        """Bind the configured address and start serving.  A no-op while serving.

        A bridge that was closed starts afresh -- no mission, not ready, no
        client yet -- which is what a retried scenario, whose entity and bridge
        are the attempt before's, needs from it: a gRPC server cannot be
        restarted, so a new one is made.

        Each start is a new bridge session, with a ``session_id`` of its own in
        every ``GetMission`` response, so a ``scenario_bridge`` node that
        outlives the session -- one started by hand -- starts Autoware afresh
        for the next one rather than taking its mission for a re-route.
        """
        if self._port is not None and not self._closed:
            return
        with self._lock:
            self._session_id = uuid.uuid4().hex
            self._stale_sessions_warned = set()
            self._mission = None
            self._ready = False
            self._contacted = False
            self._last_mission_poll = None
            self._turn_indicators = None
        self._closed = False
        self._port = None
        self._server = self._new_server()
        try:
            try:
                # The port bound: the one asked for, or the ephemeral one ":0"
                # picked.  A failed bind raises a RuntimeError naming no server
                # (as grpcio does from the package's floor, 1.60, on); it never
                # returns 0.
                port = self._server.add_insecure_port(self._config.address)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Failed to bind the AutowareBridge server to "
                    f"{self._config.address!r} (port already in use?): {exc}"
                ) from exc
            self._server.start()
        except BaseException:
            # Neither the server nor its handler pool outlives a failed start
            # (#2321): close() stops only a bridge that started.
            self._stop_server()
            raise
        self._port = port
        logger.info("AutowareBridge server listening on port %d", self._port)

    def _stop_server(self) -> None:
        """Stop the server, wait for it to have stopped and end its handler
        pool, which grpc.Server.stop() does not."""
        server, self._server = self._server, None
        executor, self._executor = self._executor, None
        if server is not None:
            # grace=None stops immediately; only one short-lived client ever
            # connects.
            server.stop(grace=None).wait()
        if executor is not None:
            executor.shutdown(wait=True)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> AutowareBridgeConfig:
        """Return the bridge connection settings."""
        return self._config

    @property
    def port(self) -> Optional[int]:
        """The port the server is listening on.

        ``None`` while it is not listening: before :meth:`start`, after a
        failed one, and after :meth:`close`.
        """
        return self._port

    @property
    def client_connected(self) -> bool:
        """Whether the client has reported its readiness yet, ready or not.

        Neither ``GetMission`` nor a turn-indicator report counts (see the
        module docstring).
        """
        with self._lock:
            return self._contacted

    def seconds_since_mission_poll(self) -> Optional[float]:
        """Seconds since the newest ``GetMission``; ``None`` before the first."""
        with self._lock:
            last = self._last_mission_poll
        if last is None:
            return None
        return time.monotonic() - last

    @property
    def client_address(self) -> Optional[str]:
        """The address the client dials: the bound port, on this host.

        ``None`` while the server is not listening (:attr:`port` is ``None``):
        before :meth:`start`, after a failed one, and after :meth:`close`.

        A server bound to every interface (``0.0.0.0``, ``[::]``) is dialed on
        ``localhost``, which is where a stack on this host's network finds it.
        An empty or bare IPv6 host (``:50052``, ``:::50052``) never gets here:
        :class:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridgeConfig`
        refuses it.
        """
        if self._port is None:
            return None
        host = self._config.address.rsplit(":", 1)[0]
        if host in ("0.0.0.0", "[::]"):  # noqa: S104 - a bind address, not a bind
            host = "localhost"
        return f"{host}:{self._port}"

    # ------------------------------------------------------------------
    # Servicer callbacks (run on the server thread pool)
    # ------------------------------------------------------------------

    def _mission_response(self) -> pb2.GetMissionResponse:
        """Build the ``GetMission`` response from the current mission state."""
        with self._lock:
            mission = self._mission
            version = self._mission_version
            session_id = self._session_id
            self._last_mission_poll = time.monotonic()
        if mission is None:
            return pb2.GetMissionResponse(available=False, session_id=session_id)
        initial, goal, waypoints = mission
        return pb2.GetMissionResponse(
            available=True,
            initial_pose=_pose_to_proto(initial),
            goal=_pose_to_proto(goal),
            waypoints=[_pose_to_proto(pose) for pose in waypoints],
            mission_version=version,
            session_id=session_id,
        )

    def _record_readiness(self, ready: bool, session_id: str = "") -> Optional[str]:
        """Latch the readiness the client reported: once ready, stay ready.

        A report carrying another session's ``session_id`` is refused -- neither
        readiness nor contact: a client that outlives a session (a node started
        by hand) can still report for the last session's mission after
        :meth:`start` has begun the next, when its ``GetMission`` failed in the
        gap (#2715).  The servicer fails that RPC with ``FAILED_PRECONDITION``,
        so the client does not take it as reported: it reports again, and polls
        the mission, on its next tick, where it meets this session.  It is
        warned about once per session it names.  An empty ``session_id`` is a
        client that predates the field, and is accepted.

        Reporting is order-tolerant: a transient ``ready=False`` arriving after a
        ``True`` (e.g. the Autoware readiness aggregator briefly regressing) must
        not clear a readiness the tick loop may not have observed yet.  The entity
        already treats ``is_ready()`` as sticky, so latching here keeps the two
        sides consistent and robust to report ordering.

        Returns:
            Why the report was refused, for the RPC's status details, or
            ``None`` when it was taken.
        """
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
                refusal = None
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

    def _record_turn_indicators(self, command: int) -> None:
        """Keep the newest turn-indicator command for the tick loop to take.

        Not contact (:attr:`client_connected`): Autoware's control publishes
        the command before the AD API is up.
        """
        with self._lock:
            self._turn_indicators = command

    # ------------------------------------------------------------------
    # AutowareBridge contract (driven by the entity / tick loop)
    # ------------------------------------------------------------------

    def configure(
        self,
        initial_pose: BridgePose,
        goal: BridgePose,
        waypoints: Optional[Sequence[BridgePose]] = None,
    ) -> None:
        with self._lock:
            self._mission = (
                initial_pose,
                goal,
                tuple(waypoints) if waypoints is not None else (),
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
                tuple(waypoints) if waypoints is not None else (),
            )
            self._mission_version += 1
            count, version = len(self._mission[2]), self._mission_version
        logger.info(
            "AutowareBridge mission %d: re-routed (%d waypoint(s))", version, count
        )

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    def take_turn_indicators(self) -> Optional[int]:
        with self._lock:
            command = self._turn_indicators
            self._turn_indicators = None
        return command

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._port is None or self._server is None:
            # Never bound: there is nothing listening to stop.
            return
        # No thread of the server outlives close() (#2257).
        self._stop_server()
        logger.info("AutowareBridge server on port %d stopped", self._port)
        # Nothing listens there any more: port and client_address say so.
        self._port = None
