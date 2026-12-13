"""Minimal contract between a scenario and the Autoware stack that drives its ego.

The whole init sequence (localization pose initialization -> route/goal setting ->
engage / change-to-autonomous) runs on the Autoware side of the bridge, in the
framework's own ``scenario_bridge`` ROS 2 node
(:mod:`~autoware_carla_scenario.autoware_bridge.ros_bridge.node`), not step by
step from the scenario's tick loop.  Through Autoware's AD API, that node:

* initializes localization at the mission's initial pose itself
  (``/api/localization/initialize``), unless its ``initialize_localization``
  parameter is off (ground-truth / E2E stacks);
* sets the route to the goal, through the mission's waypoints
  (``/api/routing/set_route_points``);
* engages itself (``/api/operation_mode/change_to_autonomous``, behind its
  ``auto_engage`` parameter), and folds localization, routing and
  operation-mode state into a single readiness flag with the readiness
  aggregator it runs in-process
  (:class:`~autoware_carla_scenario.autoware_bridge.ros_bridge.ad_api.ReadinessAggregator`).

So the scenario framework only needs to (1) hand Autoware the scenario's initial
pose and goal, and (2) wait for a single "ready" (initialized + routed + engaged
and now driving) signal.  That is the entire contract below.

The framework core depends only on the abstract :class:`AutowareBridge`.  The
concrete gRPC transport hosts the ``AutowareBridge`` *server*; the
``scenario_bridge`` node is the *client* that dials it (see the topology note
in ``proto/autoware_bridge/v0/autoware_bridge.proto``).  All ROS 2 / Autoware AD
API I/O lives in that node, under :mod:`.ros_bridge`, which runs in Autoware's
ROS 2 environment; the rest of this package, and the framework, never imports
ROS 2 / rclpy.  Tests use
:class:`~autoware_carla_scenario.autoware_bridge.fake.FakeAutowareBridge`.

Ego pose/velocity for scenario conditions is NOT part of this contract: it is
read directly from the shared CARLA world (see :class:`AutowareEgoEntity`), so
the bridge carries only the readiness handshake.  What Autoware *believes* the
ego's pose is -- its localization estimate -- does flow back
(:meth:`AutowareBridge.latest_localization`): the run's localization metrics
compare it with the CARLA ground truth (``docs/metrics.md``, "Localization").
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


def _check_number(key: str, value: float) -> None:
    """Refuse *value*, a float field as a mapping left it, unless it is an int
    or a float: not a bool, which ``float()`` takes as 0 or 1, nor a quoted
    number or ``None``, which ``math.isfinite()`` refuses with a ``TypeError``
    naming no field.  :mod:`..ros2.config` checks its own fields so, headed
    with the command source.  Not imported from there, nor is
    :func:`~autoware_carla_scenario.seed.check_whole_number`: the
    ``scenario_bridge`` node imports this package alone, without the rest of
    the framework (:func:`~autoware_carla_scenario.autoware_stack.bridge_node.host_python_root`).

    Raises:
        ValueError: naming *key*.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number, got {value!r}")


def _finite(value: float) -> bool:
    """``math.isfinite(value)``, false for an int no float can hold
    (``10**400``), which it refuses with an ``OverflowError`` naming no
    field (#3256)."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_host_port(address: str) -> bool:
    """Whether *address* is ``host:port``: a host, a colon, and a port of
    ASCII digits from 0 to 65535.  Split at the last colon, so a bracketed
    IPv6 host (``[::1]:50052``) is one; a bare one is not: gRPC reads
    ``::1`` as that host at port 443, and ``::1:50052`` as no address."""
    host, colon, port = address.rpartition(":")
    if not colon or not host.strip() or not port or len(port) > 5:
        return False
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        return False
    for char in port:
        if char not in "0123456789":
            return False
    return int(port) <= 65535


@dataclass(frozen=True)
class AutowareBridgeConfig:
    """Connection settings for a concrete :class:`AutowareBridge`.

    Attributes:
        address: ``host:port`` the bridge gRPC server (hosted by the framework)
            binds to and that the ``scenario_bridge`` node, its client, dials.
        timeout_s: Deprecated, and never had an effect: ``None`` (the default)
            or a positive, finite number, which is logged as ignored.  The
            ``scenario_bridge`` node's RPC timeouts are its own ROS parameters
            (``rpc_timeout_s``, ``mission_poll_timeout_s``), set with the
            launcher's ``bridge_parameters`` -- the one place the node's
            settings live, and the only one that reaches a node the framework
            did not start.
        ready_timeout_ticks: Maximum world ticks to wait for Autoware to become
            ready before the scenario fails.  At 20 Hz, ``1200`` is ~60 s.  When
            the framework launches Autoware itself, they are counted from when
            the stack reaches the bridge, not from when it was started: what
            they cover is routing and engaging.
        boot_timeout_s: When the framework launches Autoware itself, the
            wall-clock seconds the stack has to reach the bridge before the
            scenario ends.  Launching Autoware takes as long as it takes,
            whatever the world does meanwhile, so it is not measured in ticks.
            The stack reaches the bridge when its interface node first reports
            its readiness, ready or not
            (:attr:`AutowareBridge.client_connected`), which the
            ``scenario_bridge`` node does once Autoware can be routed: its
            localization is INITIALIZED -- the pointcloud map loaded and NDT
            aligned at the mission's initial pose, or a GNSS fix taken -- or,
            when it does not initialize localization, the mission planner has
            left UNKNOWN.  Not when the node has started, nor when it first
            asks for the mission, which it does as soon as Autoware's AD API is
            up, to have the initial pose to localize at.  A node that never
            reports until it is ready (one older than this, or a client of
            your own) keeps the whole startup under this timeout.
        boot_tick_period_s: How long each tick waits while the stack is still
            starting, so the world advances at about real time rather than
            hundreds of simulated seconds before Autoware is there to see them.
        base_link_offset_m: Signed offset along the ego's forward axis from the
            CARLA actor's origin to Autoware's ``base_link`` (the rear axle), in
            metres -- negative, as the axle is behind the vehicle's centre.  The
            initial pose and the goal Autoware is handed are moved by it.
            ``None`` derives it from the vehicle (see
            :func:`~autoware_carla_scenario.driver.observation.rear_axle_offset`);
            set it to the half wheelbase Autoware's vehicle model uses when the
            two must agree to the centimetre.
        liveness_timeout_s: Once the stack is ready, the wall-clock seconds it
            may go without asking for the mission before the run ends: the
            ``scenario_bridge`` node keeps asking every ``route_watch_period_s``
            of wall-clock time (a steady-clock timer, whatever
            ``use_sim_time`` says, so a world slower than real time is not
            taken for a dead stack) while the AD API is up, so silence means
            the node, or the AD API behind it, is gone, and the ego would drive on the last control it
            was given.  Watched only once the stack has asked after it became
            ready, so a node that stops asking then (``route_watch_period_s``
            of 0 or less) is not mistaken for a dead one.  ``0`` turns it off.
            It must be comfortably above the longest wall-clock gap between
            two polls of a healthy node: one period plus one poll's timeout
            (``route_watch_period_s + mission_poll_timeout_s``, 1 s + 1 s by
            default), and twice that so a single lost poll is not a dead
            stack.  A launcher the framework ships refuses a smaller one when
            its ``bridge_parameters`` set those
            (:func:`~autoware_carla_scenario.autoware_stack.bridge_node.liveness_timeout_problem`);
            a node started elsewhere is not seen, so keep to it there by
            hand.

    Every number is an int or a float: a bool or a quoted number is
    refused, not read as 0, 1 or the number.  Built from a mapping (the
    ``autoware`` group, ``driver.bridge``), a null or absent setting is its
    default.

    Raises:
        ValueError: Naming the field and the value, when ``address`` is not a
            ``host:port`` string with a port from 0 to 65535 (``localhost:0``
            binds an ephemeral port; an IPv6 host is bracketed,
            ``[::1]:50052``), ``ready_timeout_ticks`` is not a positive whole
            number (``1200``, or ``1200.0`` kept as the int ``1200``),
            ``timeout_s`` (when given) or ``boot_timeout_s`` is not positive
            and finite, ``boot_tick_period_s`` or ``liveness_timeout_s`` is
            negative or not finite, or ``base_link_offset_m`` is not finite;
            or any of them is not a number.
    """

    address: str = "localhost:50052"
    timeout_s: Optional[float] = None
    ready_timeout_ticks: int = 1200
    base_link_offset_m: Optional[float] = None
    boot_timeout_s: float = 300.0
    boot_tick_period_s: float = 0.05
    liveness_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        # A mapping (a Hydra node) is not coerced: a field typed float may
        # hold a quoted "1200" or a bool, which float() would take (True is
        # one tick, a 1 m offset) or math.isfinite() refuse with a TypeError
        # naming no field; and ``liveness_timeout_s: false`` would turn the
        # liveness check off.  Hydra reads ``=nan`` and ``=inf`` as floats,
        # and a NaN fails every comparison: a NaN ready or boot timeout never
        # fires, and the run waits for the stack forever.  The messages name
        # the field; the caller prefixes the group it came from
        # (``autoware.``), and reads a null setting as the default
        # (:func:`~autoware_carla_scenario.utils.config.null_as_default`).
        address = self.address
        if not isinstance(address, str) or not _is_host_port(address):
            # Else refused only when the gRPC server starts, with the ego; or
            # not at all: gRPC binds ``localhost`` at port 443 and
            # ``localhost:99999`` at 99999 modulo 65536 (#2275).
            raise ValueError(
                "address must be a host:port to bind to, with a port from 0 "
                f"to 65535, got {address!r}"
            )
        # Kept as an int: the entity compares ticks with it.
        given_ticks = self.ready_timeout_ticks
        _check_number("ready_timeout_ticks", given_ticks)
        if (
            # An int is whole and finite however large; math.isfinite()
            # refused one past the largest float with an OverflowError.
            (isinstance(given_ticks, float) and not math.isfinite(given_ticks))
            or given_ticks <= 0
            or given_ticks != math.floor(given_ticks)
        ):
            raise ValueError(
                "ready_timeout_ticks must be a positive whole number, "
                f"got {given_ticks!r}"
            )
        object.__setattr__(self, "ready_timeout_ticks", int(given_ticks))
        if self.timeout_s is not None:
            timeout_s: float = self.timeout_s
            _check_number("timeout_s", timeout_s)
            if not _finite(timeout_s) or timeout_s <= 0.0:
                raise ValueError(
                    f"timeout_s must be positive and finite, got {timeout_s!r}"
                )
            logger.warning(
                "timeout_s (%s) is deprecated and has no effect: set the "
                "scenario_bridge node's rpc_timeout_s in the launcher's "
                "bridge_parameters instead",
                timeout_s,
            )
        _check_number("boot_timeout_s", self.boot_timeout_s)
        if not _finite(self.boot_timeout_s) or self.boot_timeout_s <= 0.0:
            raise ValueError(
                "boot_timeout_s must be positive and finite, "
                f"got {self.boot_timeout_s!r}"
            )
        _check_number("boot_tick_period_s", self.boot_tick_period_s)
        if not _finite(self.boot_tick_period_s) or self.boot_tick_period_s < 0.0:
            raise ValueError(
                "boot_tick_period_s must be finite and not negative, "
                f"got {self.boot_tick_period_s!r}"
            )
        liveness = self.liveness_timeout_s
        _check_number("liveness_timeout_s", liveness)
        if not _finite(liveness) or liveness < 0.0:
            raise ValueError(
                f"liveness_timeout_s must be finite and not negative, got {liveness!r}"
            )
        if self.base_link_offset_m is not None:
            offset: float = self.base_link_offset_m
            _check_number("base_link_offset_m", offset)
            if not _finite(offset):
                raise ValueError(f"base_link_offset_m must be finite, got {offset!r}")


@dataclass(frozen=True)
class Vector3:
    """A 3D vector (metres).  Shares the shape/name of the splatsim proto
    ``Vector3`` so the physics primitives can be unified in the future.

    Note: distinct from the frame-aware
    :class:`autoware_carla_scenario.kinematics.Vector3` - this one is the plain
    wire primitive that mirrors the proto; unifying the two is future work.
    """

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class Quaternion:
    """An orientation quaternion in ``wxyz`` order.

    Matches the splatsim/gsplat proto convention (and the alpasim ``common.Quat``
    already vendored here).  The interface node converts to/from ROS
    ``geometry_msgs/Quaternion`` (``xyzw``) internally.
    """

    w: float
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class BridgePose:
    """A full 6-DoF map-frame pose for pose initialization and goal setting.

    Mirrors the splatsim proto ``Pose`` (a :class:`Vector3` ``position`` plus a
    :class:`Quaternion` ``rotation``) so the type is shareable with that stack;
    it is also structurally ``geometry_msgs/Pose``, how Autoware and
    ``autoware_carla_interface`` hold poses, so there is no lossy conversion at
    the boundary.

    The ``position.z`` disambiguates multi-level roads (overpasses): a 2D
    ``(x, y)`` alone can match both an elevated road and the surface beneath it,
    which would let localization or the interface node's ground projection snap
    to the wrong level.  The quaternion (not a bare yaw) represents pitch/roll on
    ramps and banked segments exactly.  The scenario already knows both from its
    snapped CARLA transform, so they are carried through rather than re-estimated.

    Use :meth:`from_rpy` when the full orientation is known and
    :meth:`from_yaw` when only a planar heading is available.

    Attributes:
        position: Map-frame position (metres).
        rotation: Map-frame orientation (``wxyz`` quaternion).
    """

    position: Vector3
    rotation: Quaternion

    @classmethod
    def from_rpy(
        cls,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
    ) -> "BridgePose":
        """Build a pose from a position and roll/pitch/yaw (radians).

        The angles are intrinsic ZYX: yaw about the map Z axis, then pitch
        about the new Y axis, then roll about the body X axis (equivalently,
        extrinsic roll, pitch, yaw about the fixed map axes) -- the convention
        ROS uses, so the quaternion is the one ``geometry_msgs/Pose`` would
        carry.

        Args:
            x: Position X in the map frame (metres).
            y: Position Y in the map frame (metres).
            z: Position Z in the map frame (metres).
            roll: Rotation about the body X axis (radians).
            pitch: Rotation about the body Y axis (radians).
            yaw: Rotation about the map Z axis (radians).
        """
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        return cls(
            Vector3(x, y, z),
            Quaternion(
                w=cr * cp * cy + sr * sp * sy,
                x=sr * cp * cy - cr * sp * sy,
                y=cr * sp * cy + sr * cp * sy,
                z=cr * cp * sy - sr * sp * cy,
            ),
        )

    @classmethod
    def from_yaw(cls, x: float, y: float, z: float, yaw: float) -> "BridgePose":
        """Build a pose from a position and a planar heading (yaw about +Z).

        Args:
            x: Position X in the map frame (metres).
            y: Position Y in the map frame (metres).
            z: Position Z in the map frame (metres).
            yaw: Heading in the map frame (radians).
        """
        half = yaw * 0.5
        return cls(
            Vector3(x, y, z),
            Quaternion(w=math.cos(half), x=0.0, y=0.0, z=math.sin(half)),
        )

    def yaw(self) -> float:
        """The heading about the map Z axis (radians): the inverse of
        :meth:`from_yaw`, and the yaw of :meth:`from_rpy`."""
        q = self.rotation
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

    def moved_forward(self, distance: float) -> "BridgePose":
        """The same orientation, *distance* metres along its own forward (+X) axis.

        Forward is the body X axis, pitch included, so a pose on a ramp moves
        along the ramp rather than into it.  A negative *distance* moves back.
        """
        if distance == 0.0:
            return self
        q = self.rotation
        forward = (
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            2.0 * (q.x * q.y + q.w * q.z),
            2.0 * (q.x * q.z - q.w * q.y),
        )
        p = self.position
        return BridgePose(
            Vector3(
                p.x + distance * forward[0],
                p.y + distance * forward[1],
                p.z + distance * forward[2],
            ),
            q,
        )


@dataclass(frozen=True)
class LocalizationReport:
    """Autoware's localization estimate, as the stack reported it.

    Attributes:
        stamp_s: The estimate's stamp, in seconds of the stack's clock: with
            ``use_sim_time``, the ``/clock`` the interface node publishes,
            which is CARLA's simulated time (the world snapshot's
            ``elapsed_seconds``).
        pose: Where the stack estimates its ``base_link`` is, in the map frame.
    """

    stamp_s: float
    pose: BridgePose


class AutowareBridge(ABC):
    """Interface to the ``autoware_carla_interface`` node.

    Concrete implementations back these calls with a transport the interface
    node connects to - a gRPC server the interface node dials as a client (see
    the topology note in the proto).  :meth:`configure` records the mission for
    the client to pull; :meth:`reroute` changes its goal and waypoints part-way
    through the run; :meth:`is_ready` returns the readiness the client last
    reported.  The contract is intentionally tiny: hand Autoware the mission,
    then poll a single readiness flag.
    """

    @abstractmethod
    def configure(
        self,
        initial_pose: BridgePose,
        goal: BridgePose,
        waypoints: Optional[list[BridgePose]] = None,
    ) -> None:
        """Give Autoware the scenario's initial pose, goal and way there.

        The Autoware side owns the rest: it initializes localization at
        *initial_pose*, plans a route through *waypoints* to *goal*, and engages
        autonomous mode.

        Args:
            initial_pose: Map-frame pose to initialize localization at.
            goal: Map-frame goal pose to plan the route to.
            waypoints: Map-frame poses the route must pass through, in order.
                ``None`` or empty leaves the way to the goal to Autoware, which
                plans the shortest one. A scenario that is a particular drive
                rather than a destination -- one rendered from a recorded run,
                where leaving that road means leaving the rendered world --
                names them.
        """

    def reroute(
        self,
        goal: BridgePose,
        waypoints: Optional[list[BridgePose]] = None,
    ) -> None:
        """Send the running stack to a new *goal*, through new *waypoints*.

        A re-route part-way through the run, after :meth:`configure`: the
        mission's initial pose stays as it was, since localization is already
        running, and the stack changes the route it drives
        (``/api/routing/change_route_points``) rather than planning a first one.
        A transport hands it over as a new version of the mission, which the
        interface node keeps polling for.

        Args:
            goal: Map-frame goal pose to route to now.
            waypoints: Map-frame poses the new route must pass through, in
                order.  ``None`` or empty leaves the way there to the stack.

        Raises:
            NotImplementedError: For a bridge that cannot re-route.  The default:
                a bridge written before re-routing existed says so rather than
                leaving the stack on its old route without a word.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot re-route a running stack: "
            "it does not implement AutowareBridge.reroute()"
        )

    @abstractmethod
    def is_ready(self) -> bool:
        """Return ``True`` once Autoware is initialized, routed, engaged, and driving.

        Must be non-blocking so it can be polled once per world tick.
        """

    def take_turn_indicators(self) -> Optional[int]:
        """The newest turn-indicator command the stack reported since the last call.

        An ``autoware_vehicle_msgs/TurnIndicatorsCommand`` value
        (``ReportTurnIndicators``), or ``None`` when none arrived; the ego lights
        its indicators from it.  A bridge whose stack reports none returns
        ``None``.  Must be non-blocking, as :meth:`is_ready`.
        """
        return None

    def latest_localization(self) -> Optional[LocalizationReport]:
        """The newest localization estimate the stack reported, or ``None``.

        Kept, not taken: every tick reads the newest one again until a newer
        arrives, so how old it is at a tick is a measure of its own
        (``localization_age_s``).  A bridge whose stack reports none returns
        ``None``.  Must be non-blocking, as :meth:`is_ready`.
        """
        return None

    @property
    def client_connected(self) -> bool:
        """Whether the stack has reached this bridge yet.

        Tells a stack that is still starting from one that is routing and
        engaging: the first takes as long as Autoware takes to launch, load
        its maps and localize, in wall-clock time, and only the second is
        measured in ticks.  A stack reaches the bridge when its interface node
        first reports its readiness, ready or not, which a client does once
        its stack can be routed -- the ``scenario_bridge`` node once
        localization is INITIALIZED (or, when it does not initialize
        localization, once the mission planner is up).  Asking for the
        mission does not count: the node needs the mission's initial pose to
        localize.  A bridge that cannot tell says ``True``.
        """
        return True

    def seconds_since_mission_poll(self) -> Optional[float]:
        """Wall-clock seconds since the interface node last asked for the mission.

        How the stack is known to be alive once it is ready: the
        ``scenario_bridge`` node keeps asking, for a re-route, while the AD
        API is up.  ``None`` before it first asked, and from a bridge that
        cannot tell (the default), which turns the liveness check off.  Must
        be non-blocking, as :meth:`is_ready`.
        """
        return None

    @property
    def client_address(self) -> Optional[str]:
        """``host:port`` for the ``scenario_bridge`` node to dial, after :meth:`start`.

        ``None`` for a bridge with no address of its own.
        """
        return None

    def start(self) -> None:
        """Bring the transport up.  A bridge that needs nothing does nothing.

        Called by the ego entity when the scenario starts, so a transport that
        holds a scarce resource -- a TCP port, say -- can take it then rather
        than when the scenario was built.
        """

    def close(self) -> None:
        """Release any transport resources.  Must be idempotent.

        The default is a no-op; transport-backed implementations (e.g. a gRPC
        server) override this to stop serving and release their port.
        """
