"""ROS 2 node: drive Autoware's startup from a scenario mission and report readiness.

This is the client of the framework's ``AutowareBridge`` gRPC server, run in
Autoware's ROS 2 environment -- by the launcher, next to the stack it starts
(:mod:`autoware_carla_scenario.autoware_stack`).  It owns the whole startup
sequence through the AD API and exposes only a single readiness flag back to the
scenario runner:

1. once Autoware's AD API is up -- the services the startup calls are
   reachable, and the AD API has published a localization initialization
   state (when the node initializes localization) or a route state other
   than UNKNOWN (when it does not) -- poll
   ``GetMission`` until the scenario hands over an initial pose, a goal and
   the waypoints on the way there.  Not before: the node starts long before
   the rest of the stack, beside ``ros2 launch``, and a stack whose AD API
   went away must stop asking (the scenario's liveness check, below);
2. initialize localization at the initial pose (``/api/localization/initialize``) --
   skipped when ``initialize_localization`` is False (ground-truth / E2E stacks);
   retried while it is rejected, which on an NDT stack it is until the
   pointcloud map has loaded;
3. once Autoware can be routed -- localization INITIALIZED, or, when it is
   not initialized here, straight away -- report ``ReportReadiness(False)``
   once.  That is how the scenario knows the stack has booted: it paces the
   world to about real time until then, under ``boot_timeout_s``, and only
   then counts ``ready_timeout_ticks``.  Not the first ``GetMission``, which
   comes as soon as the AD API is up -- on an NDT stack long before its map is
   loaded -- and has to, since the mission carries the pose localization is
   initialized at;
4. set the route through the waypoints to the goal
   (``/api/routing/set_route_points``), but only once
   localization has reached INITIALIZED (the mission planner starts the route from
   the current odometry pose and rejects requests before that);
5. once localization is satisfied, the route is SET, and autonomous mode is
   available, engage once (``/api/operation_mode/change_to_autonomous``), gated
   behind ``auto_engage`` (scenario/sim only);
6. aggregate localization/routing/operation-mode state into a single readiness
   flag and push it back with ``ReportReadiness(True)``.  ``require_localization_initialized``
   controls whether localization is part of "ready".

Once readiness is reported it keeps polling ``GetMission``, every
``route_watch_period_s``, for a re-route: the scenario sending the ego somewhere
else part-way through the run (a ``RoutingAction`` in its tick loop) is served
as a new ``mission_version``, and the node changes Autoware's route to it with
``/api/routing/change_route_points`` -- once the route is SET, retrying a
rejected change on the next poll and giving up on that version, with an error
in the log, after ``reroute_max_attempts`` rejections.  Those polls are also
how the scenario knows the stack is alive (its ``liveness_timeout_s``), so
they stop while the AD API is down.  The initial pose of a
re-route is not used: localization is already running.  A re-route after the
ego has reached its goal (the route ARRIVED, which neither routing service
takes, and Autoware stopped) clears the route (``/api/routing/clear_route``),
then sets the new one and engages again as the startup did: a rejected clear
or set is retried, the two counting together toward ``reroute_max_attempts``,
and an engage whose transition falls back is engaged again.

Each ``GetMission`` answer names its bridge session (``session_id``), which
the server draws afresh every time it starts serving: one scenario, or one
attempt of it.  ``mission_version`` is not reset with a session (a restarted
server keeps counting, only one built afresh starts over), so a node that
outlives one -- started by hand for a batch, ``autoware.launcher.type=none`` --
tells the next session's mission from a re-route by the session, not the
version, and starts over for it: when the session changes, or the server answers it has no mission
after it had one (a new session before its mission), the node forgets
everything it latched for the last one, goes back to its startup tick and
stops watching for a re-route.  The new mission's startup first gets the last
session's drive out of the way -- ``/api/operation_mode/change_to_stop`` while
Autoware is still AUTONOMOUS, then ``/api/routing/clear_route`` for a route
that is not UNSET -- then initializes localization again at the new initial
pose (the ego was spawned there afresh), routes, engages, reports in and
reports ready to the new session.  A server that predates the session id sends
none, and is taken as keeping its session.

Ready means AUTONOMOUS with control enabled once the change to it is over
(``OperationModeState.is_in_transition`` false): the AD API reports AUTONOMOUS
as soon as it accepts the change.  If the mode then falls back out of
AUTONOMOUS before readiness has been reported, the engage is no longer taken
as done, and the node engages again.

Throughout the run it also forwards Autoware's turn-indicator command
(``turn_indicators_topic``, ``/control/command/turn_indicators_cmd``) with
``ReportTurnIndicators`` whenever it changes, so the framework lights the CARLA
ego's indicators, which its scenarios read; an empty topic turns that off.

And it forwards Autoware's localization estimate (``localization_topic``,
``/localization/kinematic_state``, a ``nav_msgs/Odometry``) with
``ReportLocalization``, at most one every ``localization_report_period_s`` of
the estimates' stamps (0.05 s by default), so the framework's localization
metrics compare it with the CARLA ground truth (docs/metrics.md,
"Localization"); an empty topic turns that off.

Given a ``parent_pid`` (the launcher passes the pid of the shell that starts
the stack, which ``exec``s ``ros2 launch``), it shuts itself down once that
process is gone.  Started in the background with ``(... &)``, it is not the
stack's child, and nothing else would end it when the run that started the
stack is killed outright (#2405).

The startup runs as an **idempotent reconciliation loop**: a periodic tick (and
every AD API state change) re-drives whichever step is still outstanding, so a
step that cannot complete yet -- the AD API services are not up, the mission
planner is not ready, or a gRPC call fails transiently -- is retried on the next
pass instead of being silently dropped.  The tick keeps running until readiness
has been reported; the slower route watch takes over from it then.

High-bandwidth data (sensors, control, ``/clock``, tf) never flows over the
bridge; it stays on ROS 2 topics and direct CARLA control in the interface node.
"""

from __future__ import annotations

from functools import partial
import os
import threading
import time
from typing import Optional, cast

from autoware_adapi_v1_msgs.msg import LocalizationInitializationState
from autoware_adapi_v1_msgs.msg import OperationModeState
from autoware_adapi_v1_msgs.msg import RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode
from autoware_adapi_v1_msgs.srv import ClearRoute
from autoware_adapi_v1_msgs.srv import InitializeLocalization
from autoware_adapi_v1_msgs.srv import SetRoutePoints
from .ad_api import (
    OPERATION_MODE_CHANGE_TO_AUTONOMOUS_SERVICE,
)
from .ad_api import OPERATION_MODE_CHANGE_TO_STOP_SERVICE
from .ad_api import LOCALIZATION_INITIALIZATION_STATE_TOPIC
from .ad_api import LOCALIZATION_INITIALIZE_SERVICE
from .ad_api import OPERATION_MODE_STATE_TOPIC
from .ad_api import ROUTING_CHANGE_ROUTE_POINTS_SERVICE
from .ad_api import ROUTING_CLEAR_ROUTE_SERVICE
from .ad_api import ROUTING_SET_ROUTE_POINTS_SERVICE
from .ad_api import ROUTE_STATE_UNKNOWN
from .ad_api import ROUTE_STATE_UNSET
from .ad_api import ROUTING_STATE_TOPIC
from .ad_api import ReadinessAggregator
from .ad_api import check_enum_values
from .client import Mission
from .client import ScenarioBridgeClient
from .client import LocalizationForwarder
from .client import TurnIndicatorForwarder
from .._proto import autoware_bridge_pb2 as pb2
from autoware_vehicle_msgs.msg import TurnIndicatorsCommand
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
import grpc
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock
from rclpy.clock import ClockType
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSProfile
from rclpy.qos import QoSReliabilityPolicy

#: Initial-pose covariance (row-major 6x6), matching the RViz "2D Pose Estimate"
#: default so NDT converges from roughly the same basin.
_INITIAL_POSE_COVARIANCE = [0.0] * 36
_INITIAL_POSE_COVARIANCE[0] = 0.25  # x
_INITIAL_POSE_COVARIANCE[7] = 0.25  # y
_INITIAL_POSE_COVARIANCE[35] = 0.06853891909122467  # yaw

#: How often, in wall-clock seconds, the node checks that ``parent_pid`` lives.
_PARENT_WATCH_PERIOD_S = 1.0


def _process_alive(pid: int) -> bool:
    """Whether process *pid* still exists.

    One that exists but is not this user's (``PermissionError``) is alive.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _to_ros_pose(pose: pb2.Pose) -> Pose:
    """Convert a wire ``Pose`` (position + wxyz quaternion) to ``geometry_msgs/Pose``."""
    ros = Pose()
    ros.position.x = pose.position.x
    ros.position.y = pose.position.y
    ros.position.z = pose.position.z
    ros.orientation.w = pose.rotation.w
    ros.orientation.x = pose.rotation.x
    ros.orientation.y = pose.rotation.y
    ros.orientation.z = pose.rotation.z
    return ros


def _response_ok(future) -> tuple[bool, str]:
    """Return ``(accepted, detail)`` for a finished AD API service call.

    AD API services answer with an ``autoware_adapi_v1_msgs/ResponseStatus``; a
    request is only accepted when ``status.success``.  A failed ``future`` (the
    call itself raised) or an unsuccessful status both count as "not accepted", so
    the caller can retry.

    A cancelled future is one :meth:`ScenarioBridgeNode._expire_stalled_steps`
    gave up on, and ``rclpy``'s ``Future.cancel`` runs the done callbacks with no
    result rather than raising -- so the cancellation has to be read off the
    future itself. Without that an expired request would read as accepted and
    latch ``_route_accepted`` for a route the planner never took.
    """
    if future.cancelled():
        return False, "cancelled: no answer in time"
    try:
        response = future.result()
    except Exception as error:  # noqa: BLE001 - surfaced as a retryable failure
        return False, f"call failed: {error}"
    if response is None:
        return False, "no response"
    status = getattr(response, "status", None)
    if status is None:
        return True, ""
    if status.success:
        return True, ""
    return False, f"code={status.code} {status.message}".strip()


def _latched_state_qos() -> QoSProfile:
    """Return the QoS matching the AD API state topics (reliable, transient-local, depth 1)."""
    return QoSProfile(
        depth=1,
        history=QoSHistoryPolicy.KEEP_LAST,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    )


class ScenarioBridgeNode(Node):
    """Drives Autoware from a scenario mission and reports readiness over gRPC."""

    def __init__(self) -> None:
        super().__init__("scenario_bridge")

        tick_period_s = self._declare_parameters()
        self._tick_period_s = tick_period_s

        self._client = ScenarioBridgeClient(self._bridge_address)
        self._aggregator = ReadinessAggregator(
            require_localization=self._require_localization
        )

        # Startup state, guarded by ``_lock`` (the tick timer and the three AD API
        # state callbacks all advance concurrently under a MultiThreadedExecutor).
        # One latch per step, set before its request is issued and cleared again
        # only if the request is rejected: an accepted step is never re-sent, a
        # failed one retries on the next pass.
        self._lock = threading.RLock()
        # Latch name -> (monotonic time it was issued, its future). An entry lives
        # only while a request is in flight; _expire_stalled_steps drops the ones
        # that were never answered.
        self._inflight: dict = {}
        self._mission: Optional[Mission] = None
        self._localization_requested = False
        self._route_requested = False
        # Whether THIS bridge's set-route request for the current mission has been
        # accepted. The observed RouteState is transient-local, so on a (re)start a
        # pre-existing route already reads SET; without this flag the bridge would
        # treat that stale route as the mission's and engage / report ready against
        # the old goal. Gates completion until our own route has landed.
        self._route_accepted = False
        self._engage_requested = False
        # Whether the operation mode has read AUTONOMOUS since the engage was
        # requested: a mode that then drops out of it before readiness is
        # reported, or while re-engaging after arrival (_reengaging), is a
        # transition that fell back, and frees the engage latch.
        self._engage_saw_autonomous = False
        # Set when a re-route after arrival is engaged again (the route
        # cleared); cleared once AUTONOMOUS is engaged.  While set, an engage
        # whose transition falls back is retried as at startup, though
        # readiness has been reported.  It may stay set (a set given up on,
        # auto_engage off) harmlessly: _follow_engage acts only on an engage
        # requested.
        self._reengaging = False
        self._readiness_inflight = False
        self._readiness_reported = False
        # The not-ready ReportReadiness that tells the scenario the stack has
        # booted (it can be routed), and its in-flight latch.
        self._booted_inflight = False
        self._booted_reported = False
        # Re-routing (after readiness). Versions are the server's mission_version:
        # the one whose route Autoware took from this bridge, the one the route
        # request in flight is for, and one given up on after
        # reroute_max_attempts rejections.
        self._routed_version = 0
        self._route_request_version = 0
        self._reroute_requested = False
        # A clear_route in flight, for a re-route after the route ARRIVED.
        self._clear_requested = False
        self._reroute_rejections = 0
        self._abandoned_version: Optional[int] = None
        self._route_watch_timer = None
        # Bridge sessions (the server's session_id). Bumped by every reset of
        # the startup state, so a gRPC report that was in flight across one
        # does not latch its outcome into the new session.
        self._session_generation = 0
        # Set by a reset (and by a stray SET route, _clear_stray_route): the
        # last session's drive is still Autoware's -- its operation mode, its
        # route -- and is got out of the way (a stop, then a route clear, each
        # latched like the startup's steps) before the new mission's startup
        # runs.
        self._leftover_pending = False
        self._stop_requested = False
        self._leftover_clear_requested = False
        # The monotonic time a leftover clear was accepted while the route still
        # read SET, until a RouteState that is not SET arrives (or a reset, or
        # step_timeout_s): until then a SET read is the cleared route's, which
        # its UNSET has not replaced yet, not a stray one to clear again.  See
        # _awaiting_cleared_state.
        self._cleared_while_set_at: Optional[float] = None
        # Whether the AD API was up at the last check, for logging its changes
        # (under _lock: the tick and the route watch both check it).
        self._ad_api_was_up = False
        # Whether a LocalizationInitializationState has arrived: the pose
        # initializer publishes one (UNINITIALIZED) as soon as it is up.
        self._localization_state_seen = False

        group = ReentrantCallbackGroup()
        self._callback_group = group
        self._create_ad_api_clients(group)
        self._subscribe_ad_api_states(group)
        # The short timeout GetMission polls with: a report runs on an executor
        # thread, and an unreachable server must not pin it for rpc_timeout_s.
        self._turn_indicators = TurnIndicatorForwarder(
            self._client, self._mission_poll_timeout_s
        )
        self._turn_indicators_failing = False
        if self._turn_indicators_topic:
            self.create_subscription(
                TurnIndicatorsCommand,
                self._turn_indicators_topic,
                self._on_turn_indicators,
                1,
                callback_group=group,
            )

        self._localization = LocalizationForwarder(
            self._client,
            self._mission_poll_timeout_s,
            period_s=self._localization_report_period_s,
        )
        self._localization_failing = False
        if self._localization_topic:
            self.create_subscription(
                Odometry,
                self._localization_topic,
                self._on_localization,
                1,
                callback_group=group,
            )

        # Reconciliation tick: polls GetMission until one arrives, then re-drives
        # the outstanding startup step on every pass.  It keeps ticking (rather
        # than cancelling once the mission arrives) so any step whose service is
        # not up yet is retried; it stops only after readiness is reported.
        self._tick_timer = self._steady_timer(tick_period_s, self._tick)

        # Ends the node with the shell that started the stack (#2405).
        self._parent_watch_timer = None
        if self._parent_pid > 0:
            self._parent_watch_timer = self._steady_timer(
                _PARENT_WATCH_PERIOD_S, self._watch_parent
            )

        self.get_logger().info(
            f"scenario_bridge dialling scenario server at {self._bridge_address} "
            f"(auto_engage={self._auto_engage})"
        )

    def _declare_parameters(self) -> float:
        """Declare and read the node's ROS parameters; return the tick period.

        Localization is configurable so the node fits both the mainline AD API flow
        and stacks that localize outside it (CARLA ground-truth / E2E,
        ``localization:=false``): set ``initialize_localization`` /
        ``require_localization_initialized`` False to skip the
        ``/api/localization/initialize`` call and drop localization from readiness.
        """
        self._bridge_address = (
            self.declare_parameter("bridge_address", "localhost:50052")
            .get_parameter_value()
            .string_value
        )
        self._auto_engage = (
            self.declare_parameter("auto_engage", True).get_parameter_value().bool_value
        )
        self._init_localization = (
            self.declare_parameter("initialize_localization", True)
            .get_parameter_value()
            .bool_value
        )
        self._require_localization = (
            self.declare_parameter("require_localization_initialized", True)
            .get_parameter_value()
            .bool_value
        )
        self._map_frame = (
            self.declare_parameter("map_frame", "map")
            .get_parameter_value()
            .string_value
        )
        self._rpc_timeout_s = (
            self.declare_parameter("rpc_timeout_s", 5.0)
            .get_parameter_value()
            .double_value
        )
        # GetMission is polled from the tick with its own short timeout so an
        # unreachable scenario server can't pin a worker thread for the full
        # rpc_timeout_s each poll; the retry just comes on the next tick.
        self._mission_poll_timeout_s = (
            self.declare_parameter("mission_poll_timeout_s", 1.0)
            .get_parameter_value()
            .double_value
        )
        # An AD API call that is never answered -- the service went away between
        # the client finding it and the request landing -- leaves its future
        # pending forever. Its step is latched, so without this the startup stops
        # there silently. Past this many seconds the step is given up on and
        # retried on the next pass.
        self._step_timeout_s = (
            self.declare_parameter("step_timeout_s", 10.0)
            .get_parameter_value()
            .double_value
        )
        # Autoware's turn-indicator command, forwarded to the scenario so it
        # lights the CARLA ego's indicators; empty turns that off.
        self._turn_indicators_topic = (
            self.declare_parameter(
                "turn_indicators_topic", "/control/command/turn_indicators_cmd"
            )
            .get_parameter_value()
            .string_value
        )
        # Autoware's localization estimate, forwarded to the scenario for its
        # localization metrics; empty turns that off.
        self._localization_topic = (
            self.declare_parameter(
                "localization_topic", "/localization/kinematic_state"
            )
            .get_parameter_value()
            .string_value
        )
        # The least stamp interval between two forwarded estimates (simulated
        # seconds); 0 forwards every one.
        self._localization_report_period_s = (
            self.declare_parameter("localization_report_period_s", 0.05)
            .get_parameter_value()
            .double_value
        )
        # Once Autoware is ready, how often GetMission is polled for a re-route;
        # 0 or less stops polling then, as the node did before re-routing.
        self._route_watch_period_s = (
            self.declare_parameter("route_watch_period_s", 1.0)
            .get_parameter_value()
            .double_value
        )
        # Rejected requests for one re-route before it is given up on:
        # change_route_points calls (the route Autoware drives then stays the
        # one it had), or, after arrival, clear_route and set_route_points
        # calls together (a set given up on leaves Autoware without a route).
        self._reroute_max_attempts = (
            self.declare_parameter("reroute_max_attempts", 10)
            .get_parameter_value()
            .integer_value
        )
        # The process the node lives as long as: the shell that starts the
        # stack.  0 (or less) watches none.
        self._parent_pid = (
            self.declare_parameter("parent_pid", 0).get_parameter_value().integer_value
        )
        return (
            self.declare_parameter("tick_period_s", 0.5)
            .get_parameter_value()
            .double_value
        )

    def _create_ad_api_clients(self, group: ReentrantCallbackGroup) -> None:
        """Create the AD API service clients used to drive Autoware's startup."""
        self._init_cli = self.create_client(
            InitializeLocalization,
            LOCALIZATION_INITIALIZE_SERVICE,
            callback_group=group,
        )
        self._route_cli = self.create_client(
            SetRoutePoints, ROUTING_SET_ROUTE_POINTS_SERVICE, callback_group=group
        )
        self._change_route_cli = self.create_client(
            SetRoutePoints, ROUTING_CHANGE_ROUTE_POINTS_SERVICE, callback_group=group
        )
        self._clear_route_cli = self.create_client(
            ClearRoute, ROUTING_CLEAR_ROUTE_SERVICE, callback_group=group
        )
        self._engage_cli = self.create_client(
            ChangeOperationMode,
            OPERATION_MODE_CHANGE_TO_AUTONOMOUS_SERVICE,
            callback_group=group,
        )
        self._stop_cli = self.create_client(
            ChangeOperationMode,
            OPERATION_MODE_CHANGE_TO_STOP_SERVICE,
            callback_group=group,
        )

    def _subscribe_ad_api_states(self, group: ReentrantCallbackGroup) -> None:
        """Subscribe to the latched AD API state topics that feed the aggregator."""
        qos = _latched_state_qos()
        self.create_subscription(
            LocalizationInitializationState,
            LOCALIZATION_INITIALIZATION_STATE_TOPIC,
            self._on_localization_state,
            qos,
            callback_group=group,
        )
        self.create_subscription(
            RouteState,
            ROUTING_STATE_TOPIC,
            self._on_route_state,
            qos,
            callback_group=group,
        )
        self.create_subscription(
            OperationModeState,
            OPERATION_MODE_STATE_TOPIC,
            self._on_operation_mode_state,
            qos,
            callback_group=group,
        )

    # ------------------------------------------------------------------
    # Reconciliation loop
    # ------------------------------------------------------------------

    def _tick(self) -> None:
        """Periodic driver: poll for the mission, advance the startup, retry readiness.

        Keeps ticking (rather than cancelling once the mission arrives) so any step
        whose AD API service is not up yet is retried, and so ReportReadiness is
        retried after a transient failure even though the AD API states go
        quiescent once Autoware is ready.  Stops once readiness has been reported,
        handing over to the slower route watch (:meth:`_watch_route`).

        It polls ``GetMission`` on every pass while the AD API is up, the
        mission in hand or not, so a startup that never gets to ready (the
        scenario gave up on it) still sees the next bridge session's mission.
        """
        if self._ad_api_up():
            self._poll_mission()
        if self._mission is None:
            return
        self._advance()
        # ReportReadiness makes a blocking gRPC call, so it runs only here on the
        # tick -- never on the AD API state-callback path, where it would stall the
        # executor worker servicing that subscription.
        self._maybe_report_booted()
        self._maybe_report_ready()
        if self._readiness_reported:
            self._stop_tick()
            self._start_route_watch()

    def _advance(self) -> None:
        """Re-issue whichever startup step is still outstanding (idempotent).

        Runs on the tick and on every AD API state change.  Each step guards
        itself, so calling this repeatedly only advances the startup: it (re)issues
        localization init, then -- once localization is INITIALIZED -- the route,
        then engages.  Every AD API call is asynchronous, so this never blocks.
        """
        if self._mission is None:
            return
        with self._lock:
            self._expire_stalled_steps()
            if not self._ensure_leftover_cleared():
                return
            self._ensure_localization()
            if self._localization_ready_for_routing():
                self._ensure_route()
                self._maybe_engage()

    def _stop_tick(self) -> None:
        """Cancel the reconciliation tick once startup is complete.  Idempotent."""
        with self._lock:
            if self._tick_timer is not None:
                self._tick_timer.cancel()
                self._tick_timer = None

    def _start_tick(self) -> None:
        """Start the reconciliation tick again, for a new session.  Idempotent."""
        with self._lock:
            if self._tick_timer is None:
                self._tick_timer = self._steady_timer(self._tick_period_s, self._tick)

    def _stop_route_watch(self) -> None:
        """Stop polling for a re-route, for a new session.  Idempotent."""
        with self._lock:
            if self._route_watch_timer is not None:
                self._route_watch_timer.cancel()
                self._route_watch_timer = None

    def _start_route_watch(self) -> None:
        """Start polling for a re-route at ``route_watch_period_s``.  Idempotent."""
        with self._lock:
            if self._route_watch_timer is not None or self._route_watch_period_s <= 0:
                return
            self._route_watch_timer = self._steady_timer(
                self._route_watch_period_s, self._watch_route
            )

    def _watch_parent(self) -> None:
        """Shut down once ``parent_pid`` is gone: the stack it started is."""
        if _process_alive(self._parent_pid):
            return
        if self._parent_watch_timer is not None:
            self._parent_watch_timer.cancel()
            self._parent_watch_timer = None
        self.get_logger().warning(
            f"process {self._parent_pid}, which started the stack, is gone: "
            "scenario_bridge shuts down"
        )
        # Ends main()'s executor.spin(), which then cleans up.
        rclpy.try_shutdown()

    def _steady_timer(self, period_s: float, callback):  # noqa: ANN001, ANN202
        """A timer on the steady (wall) clock, whatever ``use_sim_time`` says.

        The tick and the route watch poll the scenario's gRPC server, which
        lives in wall-clock time (as does the parent watch's one-second check): the scenario judges the stack alive by how long, in wall-clock
        seconds, it has gone without a ``GetMission`` (``liveness_timeout_s``),
        and a world ticking slower than real time -- or stalled between
        ticks -- would otherwise stretch the polls on the ROS clock, which
        follows CARLA's ``/clock``, into a false "stack gone".  Nor does
        anything here wait on simulated time: the startup steps are retries.
        """
        return self.create_timer(
            period_s,
            callback,
            callback_group=self._callback_group,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )

    # ------------------------------------------------------------------
    # Mission acquisition
    # ------------------------------------------------------------------

    def _ad_api_missing(self) -> list[str]:
        """What of the AD API the startup needs is not up; empty once all of it is.

        The services the startup calls (localization's only when it
        initializes localization, the engage only when it engages), and a
        state that says the AD API is publishing:

        * initializing localization, a ``LocalizationInitializationState``.
          Not a route state: the mission planner reports UNKNOWN until it has
          the map *and* odometry, and odometry only comes once localization
          is initialized -- from the mission's initial pose, which the node
          would never ask for.  The route still waits for UNSET
          (:meth:`_ensure_route`), as it always did.
        * localizing outside the AD API, a route state other than UNKNOWN:
          odometry is there regardless, so UNSET means the planner is up.
        """
        missing: list[str] = []
        if self._init_localization and not self._init_cli.service_is_ready():
            missing.append(LOCALIZATION_INITIALIZE_SERVICE)
        if not self._route_cli.service_is_ready():
            missing.append(ROUTING_SET_ROUTE_POINTS_SERVICE)
        if self._auto_engage and not self._engage_cli.service_is_ready():
            missing.append(OPERATION_MODE_CHANGE_TO_AUTONOMOUS_SERVICE)
        if self._init_localization:
            if not self._localization_state_seen:
                missing.append(
                    f"{LOCALIZATION_INITIALIZATION_STATE_TOPIC} (no localization "
                    "state yet: the pose initializer is not up)"
                )
        elif self._aggregator.route_state == ROUTE_STATE_UNKNOWN:
            missing.append(
                f"{ROUTING_STATE_TOPIC} (no route state yet: the mission "
                "planner is not up)"
            )
        return missing

    def _ad_api_up(self) -> bool:
        """Whether the AD API is up, so the node may ask for the mission.

        ``GetMission`` is what tells the scenario, once Autoware is ready,
        that the stack is alive, so it is asked only while the AD API is:
        the silence ends a run whose stack died.  Before that the AD API is
        what the startup's steps call.  Logs each change.
        """
        with self._lock:
            missing = self._ad_api_missing()
            if not missing:
                if not self._ad_api_was_up:
                    self._ad_api_was_up = True
                    self.get_logger().info(
                        "Autoware's AD API is up; asking the scenario for the mission"
                    )
                return True
            if self._ad_api_was_up:
                self._ad_api_was_up = False
                self.get_logger().error(
                    "Autoware's AD API went away (" + ", ".join(missing) + "); "
                    "not asking the scenario for the mission until it is back"
                )
            else:
                self.get_logger().info(
                    "Waiting for Autoware's AD API before asking the scenario for "
                    "the mission: " + ", ".join(missing),
                    throttle_duration_sec=10.0,
                )
            return False

    def _poll_mission(self) -> None:
        """Poll the scenario server once; store the mission when it is available."""
        try:
            mission = self._client.get_mission(timeout=self._mission_poll_timeout_s)
        except grpc.RpcError as error:
            # The scenario server may not be up yet; keep polling.
            self.get_logger().debug(f"GetMission not ready: {error}")
            return
        with self._lock:
            if self._follow_session(mission):
                return
            if self._mission is None and mission is not None:
                self._mission = mission
                self.get_logger().info(
                    "Received scenario mission; driving Autoware startup"
                )

    def _follow_session(self, mission: Optional[Mission]) -> bool:
        """Start afresh if the server is in a new bridge session (under ``_lock``).

        A new session is a mission with another ``session_id`` than the one in
        hand, or no mission at all once there was one: the server answers
        ``available=False`` only before a session's mission, so the scenario
        (or attempt) the node was starting is over.  Then every latch of the
        last session is dropped (:meth:`_reset_startup`) and *mission*, if
        any, becomes the one the startup drives.  A mission without a session
        id, from a server that predates it, is the session in hand.

        Returns:
            Whether the node started afresh.
        """
        current = self._mission
        if current is None:
            return False
        if mission is None:
            self._reset_startup(
                "The scenario's bridge has no mission any more: a new bridge "
                "session, which has not handed its mission over yet"
            )
            return True
        if not mission.is_new_session_after(current):
            return False
        self._reset_startup(
            f"A new bridge session (mission {mission.version}, session "
            f"{mission.session}) replaced the one Autoware was started for"
        )
        self._mission = mission
        return True

    def _reset_startup(self, reason: str) -> None:
        """Forget everything latched for the last session (under ``_lock``).

        Requests still in flight are given up on (their answers are ignored),
        the route watch stops and the startup tick runs again, from the top:
        the last session's drive is got out of the way
        (:meth:`_ensure_leftover_cleared`), localization is initialized again
        -- it is still INITIALIZED, at where the last session left the ego --
        and the new mission is routed, engaged and reported to the new session.
        """
        self._session_generation += 1
        for _issued_at, future in list(self._inflight.values()):
            future.cancel()
        self._inflight.clear()
        self._mission = None
        self._localization_requested = False
        self._route_requested = False
        self._route_accepted = False
        self._engage_requested = False
        self._engage_saw_autonomous = False
        self._reengaging = False
        self._readiness_inflight = False
        self._readiness_reported = False
        self._booted_inflight = False
        self._booted_reported = False
        self._routed_version = 0
        self._route_request_version = 0
        self._reroute_requested = False
        self._clear_requested = False
        self._reroute_rejections = 0
        self._abandoned_version = None
        self._stop_requested = False
        self._leftover_clear_requested = False
        self._leftover_pending = True
        self._cleared_while_set_at = None
        if self._init_localization:
            # Initialized again from the new mission's initial pose; until the
            # AD API says it is, the last session's localization is no use.
            self._aggregator.localization_initialized = False
        self._stop_route_watch()
        self._start_tick()
        self.get_logger().warning(
            f"{reason}; starting Autoware's startup afresh for it"
        )

    def _watch_route(self) -> None:
        """Poll the mission once more; change Autoware's route to a new version.

        Runs on the route-watch timer, after readiness.  A failed poll is retried
        on the next one, and so is a change the AD API could not take yet.
        Nothing is asked while the AD API is down: the scenario's liveness
        check then sees the stack is gone.
        """
        if not self._ad_api_up():
            return
        polled = True
        try:
            mission = self._client.get_mission(timeout=self._mission_poll_timeout_s)
        except grpc.RpcError as error:
            self.get_logger().debug(f"GetMission failed while watching: {error}")
            mission = None
            polled = False
        with self._lock:
            if polled and self._follow_session(mission):
                # The startup tick, running again, takes it from here.
                mission = None
            current = self._mission
            if (
                mission is not None
                and current is not None
                and mission.version != current.version
            ):
                self.get_logger().info(
                    f"The scenario re-routed (mission {current.version} -> "
                    f"{mission.version}, {len(mission.waypoints)} waypoint(s)); "
                    "changing Autoware's route"
                )
                self._mission = mission
                self._reroute_rejections = 0
            self._expire_stalled_steps()
            self._ensure_reroute()
        # A re-route after arrival goes through the startup's own steps once the
        # route is cleared; the AD API states, which drive them otherwise, may
        # have gone quiet while one of their services was not up.
        self._advance()

    # ------------------------------------------------------------------
    # Startup steps (each called under _lock, each idempotent + retrying)
    # ------------------------------------------------------------------

    def _issue(self, client, request, latch: str, label: str) -> None:
        """Set *latch*, fire *request*; its response clears *latch* iff rejected.

        Shared by all five startup steps (initializing localization, setting the
        route, changing it, clearing it, and engaging).  The latch is set before
        the call so a concurrent pass won't re-issue the same request;
        :meth:`_on_step_response` clears it again only on rejection, so an
        accepted step stays latched (never re-sent) while a failed one is
        retried on the next pass.  Called under
        ``_lock``; ``call_async`` never completes synchronously, so the callback
        runs later.
        """
        setattr(self, latch, True)
        future = client.call_async(request)
        self._inflight[latch] = (time.monotonic(), future)
        future.add_done_callback(
            partial(self._on_step_response, latch=latch, label=label)
        )

    def _expire_stalled_steps(self) -> None:
        """Un-latch any step whose request was never answered (under ``_lock``).

        A rejected request clears its own latch through :meth:`_on_step_response`.
        A request that is never answered at all does not: its future stays pending,
        the callback never runs, and the latch that stops the step being re-issued
        stays set for the life of the node. The startup then sits there, with
        nothing in the log to say which step it is waiting on.

        Cancelling the future first keeps a late answer from clearing a latch that
        by then belongs to the retry.
        """
        if not self._inflight:
            return
        now = time.monotonic()
        for latch, (issued_at, future) in list(self._inflight.items()):
            if future.done() or now - issued_at < self._step_timeout_s:
                continue
            self._inflight.pop(latch, None)
            future.cancel()
            setattr(self, latch, False)
            self.get_logger().warning(
                f"{latch.lstrip('_').replace('_', ' ')} got no answer within "
                f"{self._step_timeout_s:.0f}s; giving up on it and retrying"
            )

    def _on_step_response(self, future, *, latch: str, label: str) -> None:
        with self._lock:
            # Only the request in flight for *latch* answers it: a future
            # _expire_stalled_steps gave up on (cancelling it runs its
            # callback too) must not pop, or clear the latch of, the retry
            # issued since (#2323).
            entry = self._inflight.get(latch)
            if entry is None or entry[1] is not future:
                return
            del self._inflight[latch]
        ok, detail = _response_ok(future)
        if ok:
            self.get_logger().info(f"{label} accepted")
            if latch in ("_route_requested", "_reroute_requested"):
                # The planner accepted OUR route for the current mission, so the
                # SET routing state that follows is this mission's, not a stale one.
                with self._lock:
                    self._route_accepted = True
                    self._routed_version = self._route_request_version
                    self._reroute_rejections = 0
                    # Unlike the startup's steps, a route change is not done
                    # once: the next re-route needs the latch free again.  Only
                    # the change's own answer frees it: a set's answer does
                    # not free a change in flight (#2217).
                    if latch == "_reroute_requested":
                        self._reroute_requested = False
            elif latch == "_clear_requested":
                # The ARRIVED route is gone: route the new mission and engage
                # again with the startup's steps, which run once it is UNSET.
                with self._lock:
                    self._clear_requested = False
                    self._route_requested = False
                    self._route_accepted = False
                    self._engage_requested = False
                    self._engage_saw_autonomous = False
                    self._reengaging = True
            elif latch == "_leftover_clear_requested":
                # The last session's route is gone: the new mission's startup
                # runs (its route still waits for the state to read UNSET).
                with self._lock:
                    self._leftover_pending = False
                    # Only a SET still read is stale: an UNSET that came ahead
                    # of this answer has nothing left to replace (#4302).
                    if self._aggregator.route_set:
                        self._cleared_while_set_at = time.monotonic()
            return
        # Rejected (e.g. service not settled yet / ERROR_PLANNER_UNREADY): clear
        # the latch so the next pass retries.
        with self._lock:
            setattr(self, latch, False)
            # A set_route_points after readiness is a re-route's, the one after
            # an ARRIVED route was cleared: capped like a change (#2811).
            rerouting = latch in ("_reroute_requested", "_clear_requested") or (
                latch == "_route_requested" and self._readiness_reported
            )
            if rerouting:
                self._reroute_rejections += 1
                if self._reroute_rejections >= self._reroute_max_attempts:
                    self._abandoned_version = self._route_request_version
                    if latch == "_reroute_requested":
                        what = label
                        outcome = "Autoware keeps the route it has"
                    else:
                        # The clear's and the set's rejections count together.
                        what = "a re-route's route clear/set"
                        outcome = (
                            "Autoware is left without a route"
                            if latch == "_route_requested"
                            else "Autoware keeps the route it has"
                        )
                    self.get_logger().error(
                        f"{what} to mission {self._route_request_version} rejected "
                        f"{self._reroute_rejections} times (last: {label}, {detail}); "
                        f"giving up on it -- {outcome}"
                    )
                    return
        self.get_logger().warning(f"{label} rejected ({detail}); will retry")

    def _ensure_leftover_cleared(self) -> bool:
        """Get the last session's drive out of the new session's way.

        After a reset (:meth:`_reset_startup`), or once a SET route turns out
        not to be this node's (:meth:`_clear_stray_route`): Autoware still has
        the route the last session set (or the stray one), which the AD API
        takes no new route over (set_route_points wants UNSET), and may still be
        driving it, which it does not clear a route under.  So a stack still
        AUTONOMOUS is stopped (``change_to_stop``), then a route that is not
        UNSET cleared (``clear_route``); each is latched and retried on
        rejection as the startup's steps are.  UNKNOWN waits: the planner is not up.

        Returns:
            Whether the new mission's startup may run.
        """
        if not self._leftover_pending:
            return True
        state = self._aggregator.route_state
        if state == ROUTE_STATE_UNSET:
            self._leftover_pending = False
            return True
        if state == ROUTE_STATE_UNKNOWN or self._leftover_clear_requested:
            return False
        # A clear accepted and its UNSET still to come; or a request of ours
        # that owns, changes or clears the route still in flight: nothing is
        # stopped or cleared under it.
        if self._awaiting_cleared_state() or any(
            latch in self._inflight
            for latch in ("_route_requested", "_reroute_requested", "_clear_requested")
        ):
            return False
        if self._aggregator.autonomous_mode:
            if not self._stop_requested and self._stop_cli.service_is_ready():
                self._issue(
                    self._stop_cli,
                    ChangeOperationMode.Request(),
                    "_stop_requested",
                    "change_to_stop (the last session's drive)",
                )
            return False
        if self._clear_route_cli.service_is_ready():
            self._issue(
                self._clear_route_cli,
                ClearRoute.Request(),
                "_leftover_clear_requested",
                "route clear (the last session's route)",
            )
        return False

    def _awaiting_cleared_state(self) -> bool:
        """Whether a leftover clear accepted under SET awaits its UNSET (``_lock``).

        Set only when the route still read SET as the clear's answer came, so
        an UNSET processed ahead of the answer leaves nothing to wait for;
        dropped by the next RouteState that is not SET, by a reset
        (:meth:`_reset_startup`), and after ``step_timeout_s`` in case that
        RouteState never comes.
        """
        since = self._cleared_while_set_at
        if since is None:
            return False
        if time.monotonic() - since >= self._step_timeout_s:
            self._cleared_while_set_at = None
            return False
        return True

    def _ensure_localization(self) -> None:
        """(Re)issue ``/api/localization/initialize`` until the AD API accepts it.

        No-op when ``initialize_localization`` is ``False`` (stacks that localize
        outside the AD API).  Retries only until the request is accepted; once
        accepted it waits for ``LocalizationInitializationState`` to reach
        INITIALIZED rather than re-sending the pose (which would reset NDT).

        This service call is the only path.  The mission's pose used to be
        published on ``/initialpose`` as well, which ``initial_pose_adaptor``
        forwards to this same service -- so localization was initialized twice
        from one pose, and not with the same one: the adaptor fits the position
        to the map and overwrites the covariance with RViz's, while this sends
        the pose and covariance as given.  Which landed last was down to
        arrival order.  The topic was there to place the ego as well as localize
        it; the scenario spawns the ego at that pose now, so localizing is all
        that was left, and this is the call that does it -- synchronously
        answered, so a rejection can be retried.
        """
        if not self._init_localization or self._mission is None:
            return
        if self._localization_requested or self._aggregator.localization_initialized:
            return
        if not self._init_cli.service_is_ready():
            # AD API node not up yet; retry on the next pass.
            return
        request = InitializeLocalization.Request()
        stamped = PoseWithCovarianceStamped()
        stamped.header.frame_id = self._map_frame
        stamped.header.stamp = self.get_clock().now().to_msg()
        stamped.pose.pose = _to_ros_pose(self._mission.initial_pose)
        stamped.pose.covariance = _INITIAL_POSE_COVARIANCE
        request.pose = [stamped]
        self._issue(
            self._init_cli,
            request,
            "_localization_requested",
            "localization initialize",
        )

    def _localization_ready_for_routing(self) -> bool:
        """Whether the route may be submitted now.

        ``MissionPlanner::create_route`` starts the route from the current
        ``odometry_->pose.pose`` and rejects requests while its map/odometry
        initialization is not ready, so the route must wait until localization has
        reached INITIALIZED.  Stacks that localize outside the AD API
        (``initialize_localization=false``) publish odometry directly and never
        drive that state, so they skip the gate.
        """
        if not self._init_localization:
            return True
        return self._aggregator.localization_initialized

    def _ensure_route(self) -> None:
        """(Re)issue ``/api/routing/set_route_points`` until the planner accepts it.

        The mission planner can bounce the request (e.g. ``ERROR_PLANNER_UNREADY``)
        while it is still settling; an unsuccessful response leaves ``_route_requested``
        clear so the next pass retries.

        Held until the AD API reports UNSET. ``RoutingNode::on_set_route_points``
        takes a route in no other state, and its own starts at UNKNOWN, so a
        request made before the mission planner has published its first
        ``RouteState`` is refused with "The route is already set." against a stack
        that has no route -- hundreds of rejections and minutes of startup while
        the bridge retried into it. Waiting for UNSET is not the same as skipping
        on a SET route: a pre-existing route from an earlier run is not this
        mission's, which is what ``_route_accepted`` keeps the rest of the startup
        from mistaking it for.  Such a route is cleared, as a reset clears the
        last session's (:meth:`_clear_stray_route`), and the mission routed again.
        """
        if self._route_requested:
            return
        if not self._aggregator.route_acceptable:
            if self._aggregator.route_set:
                # UNKNOWN resolves itself once the planner publishes; SET does not.
                self._clear_stray_route()
            return
        if not self._route_cli.service_is_ready():
            return
        if self._mission is None:
            return
        # A re-route's set (after a clear) given up on is not sent again; a
        # later version is.  Only a re-route is ever abandoned.
        if self._mission.version == self._abandoned_version:
            return
        self._route_request_version = self._mission.version
        self._issue(
            self._route_cli,
            self._route_request(self._mission),
            "_route_requested",
            "route set",
        )

    def _clear_stray_route(self) -> None:
        """Clear a SET route this node did not set, then route again (under ``_lock``).

        The route is SET, no set_route_points of ours is in flight
        (``_route_requested`` is clear) and none was accepted: it is not ours.
        Either it is an earlier run's, or Autoware carried out a request this
        node had given up on -- the last session's, cancelled by a reset
        (:meth:`_reset_startup`), or one :meth:`_expire_stalled_steps` expired
        before its retry, which the AD API then rejected as "already set"
        (#4302).  Their late answers are ignored (#2323), so the route would
        never become ours, and the AD API takes no other over it.  So the
        leftover step runs again (:meth:`_ensure_leftover_cleared`: a stop
        while AUTONOMOUS, then ``clear_route``), and the mission is routed once
        the state reads UNSET.

        A route of ours whose answer is still to come is never cleared: its
        request is in flight, and so is any route change or clear, which this
        waits for.  Nor is one accepted: ``_route_accepted`` keeps
        ``_route_requested`` latched.  Whether the stray route is in fact ours
        (an expired request with the mission's goal) cannot be told from the
        ``RouteState``, so it is cleared and set again rather than adopted.
        Nothing is cleared for a mission that would not be routed after it
        (a re-route's set given up on), nor while a leftover clear accepted
        awaits its UNSET (:meth:`_awaiting_cleared_state`): the SET read until
        then is the cleared route's, and clearing it again could land after the
        mission's new route.
        """
        mission = self._mission
        if mission is None or mission.version == self._abandoned_version:
            return
        # The route a leftover clear was accepted for, its UNSET still to come.
        if self._awaiting_cleared_state():
            return
        if self._route_accepted or any(
            latch in self._inflight
            for latch in (
                "_route_requested",
                "_reroute_requested",
                "_clear_requested",
                "_stop_requested",
                "_leftover_clear_requested",
            )
        ):
            return
        self._leftover_pending = True
        self._stop_requested = False
        self._leftover_clear_requested = False
        self.get_logger().warning(
            "A route is already SET that this node did not set (an earlier "
            "run's, or a request it had given up on); clearing it "
            "(/api/routing/clear_route) to set the scenario's route"
        )

    def _route_request(self, mission: Mission) -> SetRoutePoints.Request:
        """The ``SetRoutePoints`` request for *mission*: its waypoints, then its goal.

        set_route_points and change_route_points take the same request.
        """
        request = SetRoutePoints.Request()
        request.header.frame_id = self._map_frame
        request.header.stamp = self.get_clock().now().to_msg()
        request.option.allow_goal_modification = True
        request.goal = _to_ros_pose(mission.goal)
        request.waypoints = [_to_ros_pose(pose) for pose in mission.waypoints]
        return request

    def _ensure_reroute(self) -> None:
        """(Re)issue ``/api/routing/change_route_points`` for a new mission version.

        Only once readiness has been reported -- before that the startup's own
        set_route_points routes the mission, whatever its version -- and only for
        a version Autoware does not already have, nor one given up on.  Held
        until the route is SET: the AD API changes no other (an earlier change
        still CHANGING included).  An ARRIVED route is cleared instead
        (:meth:`_ensure_route_cleared`), and the new one set as at startup.
        """
        if not self._readiness_reported or self._mission is None:
            return
        if self._reroute_requested:
            return
        # A set_route_points in flight (the one after a clear) is answered
        # first: its SET RouteState may arrive before its answer, and a change
        # issued then would send the same route again (#2217).
        if "_route_requested" in self._inflight:
            return
        version = self._mission.version
        if version == self._routed_version or version == self._abandoned_version:
            return
        if self._aggregator.route_arrived:
            self._ensure_route_cleared(version)
            return
        # RoutingNode::on_change_route_points changes a route that is SET and
        # refuses one that is not ("The route is not set yet."), including
        # while an earlier change is still CHANGING.
        if not self._aggregator.route_set:
            return
        if not self._change_route_cli.service_is_ready():
            return
        self._route_request_version = version
        self._issue(
            self._change_route_cli,
            self._route_request(self._mission),
            "_reroute_requested",
            "route change",
        )

    def _ensure_route_cleared(self, version: int) -> None:
        """Clear an ARRIVED route so a re-route to *version* can be set.

        Autoware has reached the goal and stopped, and the AD API takes no route
        in ARRIVED: change_route_points wants SET, set_route_points UNSET.
        Once the clear is accepted the startup's own steps set the new route
        when the state reads UNSET, then engage again (:meth:`_on_step_response`);
        the clear's and the set's rejections count toward
        ``reroute_max_attempts`` together, and an engage that falls back is
        retried (:meth:`_follow_engage`).
        A cleared route whose new one is not set yet (``_route_requested`` clear)
        is not cleared again.
        """
        if self._clear_requested or not self._route_requested:
            return
        if not self._clear_route_cli.service_is_ready():
            return
        self._route_request_version = version
        self._issue(
            self._clear_route_cli,
            ClearRoute.Request(),
            "_clear_requested",
            "route clear",
        )

    def _maybe_engage(self) -> None:
        """Call ``change_to_autonomous`` once the preconditions hold."""
        if self._engage_requested or not self._auto_engage:
            return
        # Require our own route to have landed, not just any observed SET route.
        if not self._route_accepted:
            return
        if not self._aggregator.can_engage:
            return
        if not self._engage_cli.service_is_ready():
            return
        self._issue(
            self._engage_cli,
            ChangeOperationMode.Request(),
            "_engage_requested",
            "change_to_autonomous",
        )

    def _maybe_report_booted(self) -> None:
        """Push ``ReportReadiness(False)`` once Autoware can be routed, retrying.

        Tells the scenario the stack has booted, which ends its paced boot
        phase (``boot_timeout_s``) and starts its ``ready_timeout_ticks``:
        localization is INITIALIZED (by this node from the mission's initial
        pose, or by a GNSS pose initializer), or, when this node does not
        initialize localization, the mission planner is up, which
        :meth:`_ad_api_missing` already waited for.  So the paced phase lasts
        through the pointcloud map loading and NDT aligning, however long
        they take, and the ticks count only routing and engaging.

        Nothing on this side waits for it: the mission is fetched, and
        localization initialized, whether the scenario has heard it or not.
        A ready report makes it moot -- it reaches the bridge as well.
        """
        with self._lock:
            if self._booted_reported or self._booted_inflight:
                return
            if self._readiness_reported or self._readiness_inflight:
                return
            if self._mission is None or self._leftover_pending:
                return
            if not self._localization_ready_for_routing():
                return
            self._booted_inflight = True
            generation = self._session_generation
            session = self._mission.session
        try:
            self._client.report_readiness(
                False, timeout=self._rpc_timeout_s, session=session
            )
        except grpc.RpcError as error:
            with self._lock:
                if generation == self._session_generation:
                    self._booted_inflight = False
            self.get_logger().warning(
                f"ReportReadiness (booted) failed ({cast(grpc.Call, error).code()}); will retry"
            )
            return
        with self._lock:
            if generation != self._session_generation:
                return  # for a session that has ended since
            self._booted_reported = True
            self._booted_inflight = False
        self.get_logger().info(
            "Autoware can be routed; told the scenario it has booted"
        )

    def _claim_readiness_report(self) -> Optional[tuple[int, str]]:
        """Latch and claim the readiness report for this caller.

        The ``_readiness_inflight`` latch (set under the lock) stops two overlapping
        ticks from both firing the RPC; already-reported or not-yet-ready both mean
        "don't send".

        Returns:
            The session generation the claim is for and the held mission's
            bridge session (which the report carries, so a server that has
            moved on to another session ignores it, #2715), or ``None`` for no
            claim.
        """
        with self._lock:
            if self._readiness_reported or self._readiness_inflight:
                return None
            # Do not report ready off a stale SET route: our mission's route must
            # have been accepted first (see _route_accepted).
            if not self._route_accepted:
                return None
            if not self._aggregator.ready:
                return None
            self._readiness_inflight = True
            session = self._mission.session if self._mission is not None else ""
            return self._session_generation, session

    def _maybe_report_ready(self) -> None:
        """Push ``ReportReadiness(True)`` once Autoware is ready, retrying on failure.

        Called only from the tick; the tick retries after a transient failure
        independently of AD API state changes, which go quiescent once Autoware is
        ready.
        """
        claim = self._claim_readiness_report()
        if claim is None:
            return
        generation, session = claim
        try:
            self._client.report_readiness(
                True, timeout=self._rpc_timeout_s, session=session
            )
        except grpc.RpcError as error:
            with self._lock:
                if generation == self._session_generation:
                    self._readiness_inflight = False
            self.get_logger().warning(
                f"ReportReadiness failed ({cast(grpc.Call, error).code()}); will retry"
            )
            return
        with self._lock:
            if generation != self._session_generation:
                return  # for a session that has ended since
            self._readiness_reported = True
            self._readiness_inflight = False
        self.get_logger().info("Autoware ready; reported readiness to the scenario")

    # ------------------------------------------------------------------
    # AD API state callbacks
    # ------------------------------------------------------------------

    def _on_localization_state(self, msg: LocalizationInitializationState) -> None:
        self._localization_state_seen = True
        self._aggregator.update_localization(msg.state)
        self._advance()

    def _on_route_state(self, msg: RouteState) -> None:
        with self._lock:
            self._aggregator.update_routing(msg.state)
            if not self._aggregator.route_set:
                self._cleared_while_set_at = None
        self._advance()

    def _on_operation_mode_state(self, msg: OperationModeState) -> None:
        with self._lock:
            self._aggregator.update_operation_mode(
                msg.mode,
                msg.is_autoware_control_enabled,
                msg.is_autonomous_mode_available,
                msg.is_in_transition,
            )
            self._follow_engage()
        self._advance()

    def _follow_engage(self) -> None:
        """Free the engage latch if the change to AUTONOMOUS fell back (under ``_lock``).

        The AD API reports AUTONOMOUS, in transition, as soon as it accepts
        ``change_to_autonomous``; a transition that does not complete takes the
        mode back out of it.  Before readiness is reported that leaves nothing
        to engage again -- the latch says it was done -- and the ego would sit
        until the scenario's timeout, so the latch is freed and the next pass
        engages again.  So is the engage of a re-route after arrival
        (``_reengaging``), until AUTONOMOUS is engaged.  Otherwise, after
        readiness, the scenario has its ready latch; what Autoware does then
        is the scenario's to judge.
        """
        if not self._engage_requested:
            return
        if self._readiness_reported and not self._reengaging:
            return
        if self._aggregator.autonomous_mode:
            self._engage_saw_autonomous = True
            if self._aggregator.autonomous_engaged:
                self._reengaging = False
            return
        if not self._engage_saw_autonomous:
            return
        self._engage_requested = False
        self._engage_saw_autonomous = False
        when = (
            "after the re-route"
            if self._readiness_reported
            else "before Autoware was ready"
        )
        self.get_logger().warning(
            f"The operation mode fell back out of AUTONOMOUS {when}; engaging again"
        )

    def _on_turn_indicators(self, msg: TurnIndicatorsCommand) -> None:
        try:
            reported = self._turn_indicators.observe(int(msg.command))
        except grpc.RpcError as error:
            # Once per outage: the next message retries, at the control rate.
            if not self._turn_indicators_failing:
                self._turn_indicators_failing = True
                self.get_logger().warning(
                    f"ReportTurnIndicators failed ({cast(grpc.Call, error).code()}); retrying"
                )
            return
        if reported is None:
            return
        if self._turn_indicators_failing:
            self._turn_indicators_failing = False
            self.get_logger().info("ReportTurnIndicators reaches the scenario again")
        if reported:
            self.get_logger().info(f"turn indicators: command {msg.command}")

    def _on_localization(self, msg: Odometry) -> None:
        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        pose = pb2.Pose(
            position=pb2.Vector3(x=p.x, y=p.y, z=p.z),
            # ROS is xyzw; the wire is wxyz.
            rotation=pb2.Quaternion(w=q.w, x=q.x, y=q.y, z=q.z),
        )
        try:
            reported = self._localization.observe(stamp_s, pose)
        except grpc.RpcError as error:
            # Once per outage: the next estimate retries.
            if not self._localization_failing:
                self._localization_failing = True
                self.get_logger().warning(
                    f"ReportLocalization failed ({cast(grpc.Call, error).code()}); retrying"
                )
            return
        # Only a report that went over says the scenario is reached again.
        if reported and self._localization_failing:
            self._localization_failing = False
            self.get_logger().info("ReportLocalization reaches the scenario again")

    def destroy_node(self) -> bool:
        """Close the gRPC channel on shutdown."""
        self._client.close()
        return super().destroy_node()


def main(args: Optional[list] = None) -> None:
    """Entry point for the ``scenario_bridge`` node."""
    check_enum_values(
        {
            "LocalizationInitializationState.INITIALIZED": (
                LocalizationInitializationState.INITIALIZED
            ),
            "RouteState.UNKNOWN": RouteState.UNKNOWN,
            "RouteState.UNSET": RouteState.UNSET,
            "RouteState.SET": RouteState.SET,
            "RouteState.ARRIVED": RouteState.ARRIVED,
            "RouteState.CHANGING": RouteState.CHANGING,
            "OperationModeState.AUTONOMOUS": OperationModeState.AUTONOMOUS,
        }
    )
    rclpy.init(args=args)
    # Shut down whatever was made, and rclpy even when the node could not
    # be (#2323).
    node: Optional[ScenarioBridgeNode] = None
    executor: Optional[MultiThreadedExecutor] = None
    try:
        node = ScenarioBridgeNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
