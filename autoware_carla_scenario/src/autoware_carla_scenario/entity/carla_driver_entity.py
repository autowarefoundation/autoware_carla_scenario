"""Ego vehicle driven by an external policy over the ``egodriver`` gRPC contract.

Where :class:`~autoware_carla_scenario.entity.ego.EgoVehicle` hands the vehicle to
CARLA's TrafficManager, this entity closes the loop against a driver policy served with
``carla-driver-interface`` or any other implementation of ``egodriver.EgodriverService``.

Each simulation tick the entity applies control; every
:attr:`~autoware_carla_scenario.driver.base.DriverClientConfig.policy_timestep_s` it also
submits fresh observations and asks the policy to re-plan.  Between policy steps the most
recent plan keeps being tracked, which is how the upstream runtime handles a policy that
runs slower than the simulation.  The turn indicators the policy asks for are lit on the
ego and held until it asks for others.

Given a ``bridge``, the entity also holds the splatsim-consistent
:class:`~autoware_carla_scenario.entity.bridged_ego.BridgeHandshake`, for a stack that
serves the policy's world -- one that renders what its cameras see, say -- and must come
up before the policy can drive: the stack pulls the scenario's mission over the bridge,
and the policy starts (its warm-up included) only once the stack reports ready.  Until
then the entity is not initialized, so the runner holds the scenario clock.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
import math
import sys
import uuid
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
    Set,
    Tuple,
)

from carla_driver_interface.driver import TurnIndicator
from carla_driver_interface.protocol import LidarSweep, pack_lidar_sweep

from ..carla_release import server_is_mini_carla
from ..coordinate.map_manager import run_carla_map
from ..debug_markers import DebugMarkers
from ..driver.base import (
    T4_SCENE_ROW_S,
    BaseEgoDriverClient,
    DriverClientConfig,
    EgoObservation,
    PolicyStep,
)
from ..driver.control import ControlConfig, TrajectoryFollower, VehicleSteering
from ..driver.control_output import ackermann_control, snapshot_control_output
from ..driver.geometry import Pose, Trajectory
from ..driver.observation import (
    AccelerationEstimate,
    RouteLine,
    ego_box,
    ego_observation,
    encode_frame_jpeg,
    lidar_points_to_rig,
    rear_axle_offset,
    route_reference_trajectory,
    route_waypoints_in_rig,
    sensor_pose_in_rig,
)
from ..driver.planning_output import planning_output_to_local
from ..driver.renderer import RendererDataBuilder
from ..ego_base_link import clear_ego_base_link, set_ego_base_link
from ..ego_plan import ego_plan_markers
from ..ego_route import EgoRoute
from ..rerun_lidar import active_recorder
from ..rerun_sensor_mount import CameraMount
from ..route.model import side_sign
from ..server import (
    BACKEND_CARLA,
    BACKEND_IN_PROCESS,
    BACKEND_MINI_CARLA,
    check_backend,
)
from ..t4 import active_recording, offer_driver_sensors, withdraw_driver_sensors
from ..utils.powertrain import ChaosPowertrain
from ..utils.turn_indicator import (
    TurnIndicatorState,
    set_turn_indicators,
    turn_indicators_of,
)
from ._policy_warmup import PolicyWarmup
from .bridged_ego import BridgeHandshake
from .externally_driven import ExternallyDrivenEgo
from .externally_driven import tire_steering_angle as _tire_steering_angle

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import typesafe_carla.carla as carla
    from t4scene import ControlOutput
    from t4scene.protobuf import t4_scene_pb2

    from ..autoware_bridge.base import AutowareBridge, AutowareBridgeConfig
    from ..autoware_stack.launcher import AutowareLauncher
    from ..coordinate import CarlaWorldPose, GroundProjectionConfig, Lanelet2Pose
    from ..driver.autoware_lateral import AutowareLateralChain, LateralChainConfig
    from ..rerun_lidar import SensorRecorder
    from ..sensor.carla_camera import CarlaCameraSensor
    from ..sensor.carla_lidar import CarlaLidarSensor
    from ..t4_scene.live import CameraImage, LiveT4Scene
    from ..t4_scene.decisions import DriverSample
    from ..traffic.base import LaneChangeDirection


logger = logging.getLogger(__name__)

#: Whether :meth:`CarlaDriverEntity._no_roadgen_for_the_default_map` has said,
#: in this process, that the default map is skipped.
_WARNED_NO_ROADGEN = False

#: The lane width a lateral shift moves by where the map gives none, m.
_LANE_WIDTH_M: float = 3.5


@dataclasses.dataclass(frozen=True)
class _LateralShift:
    """A move of the policy's lateral offset, ramped over distance driven."""

    start_m: float
    length_m: float
    from_m: float
    to_m: float

    def offset_at(self, odometer_m: float) -> float:
        """The offset once the ego has driven *odometer_m* this run."""
        if odometer_m < self.start_m:
            return self.from_m
        if self.length_m <= 0.0:
            return self.to_m
        fraction = min(1.0, (odometer_m - self.start_m) / self.length_m)
        return self.from_m + fraction * (self.to_m - self.from_m)

    def done(self, odometer_m: float) -> bool:
        return odometer_m >= self.start_m + self.length_m


#: Microseconds per second, for the contract's ``fixed64`` timestamps.
_US_PER_S: int = 1_000_000

#: Log the policy's own diagnostics every N policy steps (~1 s at 10 Hz).
_DEBUG_LOG_INTERVAL: int = 10

#: What each turn-indicator command a policy can give shows on the ego.
_SHOWN: Dict[str, TurnIndicatorState] = {
    "DISABLE": TurnIndicatorState.OFF,
    "ENABLE_LEFT": TurnIndicatorState.LEFT,
    "HAZARD": TurnIndicatorState.HAZARD,
    "ENABLE_RIGHT": TurnIndicatorState.RIGHT,
}


class CarlaDriverEntity(ExternallyDrivenEgo):
    """Ego vehicle controlled by an external driver policy.

    Args:
        config: Driver connection settings.  ``None`` uses the defaults, which dial
            ``localhost:50051``.
        control_config: Gains for the trajectory follower.  ``None`` uses the defaults.
        lateral_config: The lateral control chain (``driver.lateral``): with
            ``controller: mpc``, Autoware's TSO, publish delay and MPC steer the
            plan (:mod:`~autoware_carla_scenario.driver.autoware_lateral`), and the
            follower's longitudinal controller follows the published trajectory.
            ``None`` (or ``controller: pure_pursuit``) steers on the follower's pure
            pursuit, as before.
        client: Pre-built driver client, used by tests to substitute a fake or an
            in-process gRPC channel.  ``None`` builds an
            :class:`~autoware_carla_scenario.driver.egodriver_client.EgoDriverGrpcClient`
            from *config*.
        bridge: The bridge a stack serving the policy's world dials, for the
            mission and readiness handshake.  ``None`` (the default) runs the
            policy alone, from the first tick.
        bridge_config: Bridge connection settings.  ``None`` uses the defaults.
        launcher: Starts that stack when the scenario starts and stops it when it
            ends.  Needs a *bridge*.
        episode_name: The scenario's name, for the launcher's logs.

    Raises:
        ValueError: If a *launcher* is given without a *bridge*.
    """

    stack_name: str = "driver policy"

    #: The policy is told of the other road users by the framework: the
    #: ``renderer_data`` actors and the T4Scene's boxes.
    road_users_from_framework: bool = True

    def __init__(
        self,
        config: Optional[DriverClientConfig] = None,
        control_config: Optional[ControlConfig] = None,
        client: Optional[BaseEgoDriverClient] = None,
        *,
        bridge: Optional["AutowareBridge"] = None,
        bridge_config: Optional["AutowareBridgeConfig"] = None,
        launcher: Optional["AutowareLauncher"] = None,
        episode_name: str = "",
        lateral_config: Optional["LateralChainConfig"] = None,
        server_backend: str = BACKEND_CARLA,
    ) -> None:
        super().__init__()
        if launcher is not None and bridge is None:
            raise ValueError(
                "CarlaDriverEntity: a launcher starts a stack that dials the bridge, "
                "so it needs a bridge"
            )
        #: The handshake with the stack serving the policy's world, if any.
        self._handshake: Optional[BridgeHandshake] = None
        if bridge is not None:
            self._handshake = BridgeHandshake(
                bridge_config,
                bridge,
                self.stack_name,
                launcher=launcher,
                episode_name=episode_name,
            )
            # That stack plans from a mission, and the mission needs a goal.
            self.requires_goal = True
        check_backend(server_backend)
        self._configured_mini_carla = server_backend in (
            BACKEND_MINI_CARLA,
            BACKEND_IN_PROCESS,
        )
        self._config = config or DriverClientConfig()
        self._config.check_lateral_controller(
            lateral_config is not None and lateral_config.enabled
        )
        if client is None:
            # Imported here: the gRPC client needs grpcio, which a platform
            # without it (Pyodide) lacks; it then fails naming what needed it.
            from ..driver.egodriver_client import EgoDriverGrpcClient  # noqa: PLC0415

            client = EgoDriverGrpcClient(self._config)
        self._client = client
        self._follower = (
            TrajectoryFollower(control_config)
            if self._config.output_mode == "trajectory"
            else None
        )
        #: Autoware's lateral chain, when ``driver.lateral.controller`` is ``mpc``.
        self._lateral: Optional["AutowareLateralChain"] = None
        #: Whether this run already logged a non-finite MPC angle it skipped.
        self._warned_steer = False
        if (
            self._follower is not None
            and lateral_config is not None
            and lateral_config.enabled
        ):
            # Imported here: the chain needs scipy, which a pure-pursuit run does not.
            from ..driver.autoware_lateral import AutowareLateralChain  # noqa: PLC0415

            self._lateral = AutowareLateralChain(lateral_config, self._follower.config)

        self._cameras: List[Tuple[str, "CarlaCameraSensor"]] = []
        #: ``(logical_id, sensor, mount in the rig frame)`` per LiDAR.
        self._lidars: List[Tuple[str, "CarlaLidarSensor", Pose]] = []
        #: The frame of the sweep last written into the LiDAR recording, by LiDAR.
        self._recorded_lidar: Dict[str, int] = {}
        #: The ego's pose (the rig's, in the local frame, with its pitch and
        #: roll) on the last ticks, by simulator frame, kept while there are LiDARs and only as far back as
        #: their longest sweep interval: a sweep is recorded on the pose of the
        #: tick it was taken on, which can be before the policy step (#950).
        self._pose_history: Dict[int, Pose] = {}
        #: Each camera's mount, for the run's recording (``rerun.cameras``).
        self._camera_mounts: Dict[str, CameraMount] = {}
        #: The frame each camera's image last sent to the policy was rendered on.
        self._submitted_camera: Dict[str, int] = {}
        #: This step's new camera frames, for its T4Scene
        #: (``driver.t4_scene_cameras``): ``(logical id, the frame it was
        #: rendered on, HxWx3 BGR pixels)``.
        self._t4_images: List[Tuple[str, int, Any]] = []
        self._world: Optional["carla.World"] = None
        self._plan: Trajectory = Trajectory.empty()
        self._control_output: Optional["ControlOutput"] = None
        self._needs_active_control = False
        #: The plan as debug markers, built once per plan.
        self._plan_markers: DebugMarkers = DebugMarkers()
        self._sim_time_us: int = 0
        #: The simulator frame the policy's clock starts on (its time 0), once
        #: it does: a camera frame or sweep rendered before it -- while a
        #: bridged stack was awaited -- is no observation of the session.
        self._session_start_frame: Optional[int] = None
        self._last_policy_time_us: Optional[int] = None
        #: Every tick's ego state since the last policy step, sent as one egomotion
        #: history -- as the upstream runtime does -- rather than only the newest.
        self._pending_egomotion: List[EgoObservation] = []
        self._rear_axle_offset_m: float = 0.0
        self._session_open: bool = False
        self._drive_count: int = 0
        self._map: Optional["carla.Map"] = None
        self._renderer: Optional[RendererDataBuilder] = None
        #: The speed each vehicle starts the scenario at, by actor id.
        self._initial_speeds: Dict[int, float] = {}
        #: The run-up onto the spawn pose while it lasts (``warmup_s``).
        self._warmup: Optional[PolicyWarmup] = None
        #: What the policy is told the ego accelerates at: Autoware's estimate,
        #: not CARLA's per-step one.
        self._acceleration = AccelerationEstimate()
        #: The ego's initial speed, m/s, while the session has opened on the
        #: ego standing still and the runner has yet to set it going at it
        #: (no run-up); ``None`` once it has, or with nothing to wait for.
        self._initial_speed_pending: Optional[float] = None
        #: The turn indicators last lit at the policy's request; ``NO_COMMAND``
        #: until it asks for any.
        self._turn_indicator: TurnIndicator = TurnIndicator.NO_COMMAND
        self._pending_indicator: Optional[tuple[int, str]] = None
        self._tick_us = round(self._config.simulation_timestep_s * _US_PER_S)
        self._control_step_us = round(self._config.policy_timestep_s * _US_PER_S)
        self._planning_step_us = (
            None
            if self._config.planning_timestep_s is None
            else round(self._config.planning_timestep_s * _US_PER_S)
        )
        self._plan_count = 0
        #: The OpenDRIVE roads of the route to the scenario's goal, which pick the
        #: way the policy's road ahead takes at a fork; ``None`` without a goal.
        self._route_roads: Optional[Set[str]] = None
        #: The lanelets of that route, in order, which the road ahead runs along.
        self._route_lanelet_ids: Optional[List[int]] = None
        #: Their centre line, made from them the first time the road ahead is
        #: sent in a run (on that run's map), and again when the goal is routed
        #: to anew.
        self._route_line: Optional[RouteLine] = None
        #: Whether this run already tried to draw the route line: a route the
        #: map cannot draw is not tried again each step.
        self._route_line_tried = False
        #: Where on the route's last lanelet the road ahead ends (its s), when
        #: the goal is a place the ego stops on its way (``route.ego_stops``,
        #: :func:`~autoware_carla_scenario.route.active.is_ego_stop`): the
        #: policy is shown the road ending there, and stops at its end, rather
        #: than walked on past it.  ``None`` for a goal to drive on from.
        self._route_stop_s: Optional[float] = None
        #: How far off the lane's centreline that place is, m, positive to the
        #: left (the stop's ``offset``): the road ahead eases over to it
        #: (:func:`_road_ahead_line`).  ``0.0`` for a goal to drive on from.
        self._route_stop_offset_m: float = 0.0
        #: How far along the road ahead the ego still is from that place,
        #: m, read each step the road ahead is sent; ``None`` with no place
        #: off the centreline to pull in to.
        self._to_stop_m: Optional[float] = None
        #: Whether the ego's indicator is lit for pulling in to that place
        #: (:meth:`_pull_in_indicator`), to put it out once it is there.
        self._pulling_in = False
        #: That route as the run records it (:meth:`mission_route`): made with
        #: its centre line, one object per route.
        self._mission_route: Optional[EgoRoute] = None
        #: The road ahead last sent: the ego's pose then and the rig-frame points.
        self._road_ahead: Optional[Tuple[Pose, Any]] = None
        #: The goal as ``(x, y, yaw, z)`` in Autoware's ``map`` frame, a
        #: T4Scene's (``t4_scene_goal: scenario``): ``z`` is its lanelet's
        #: elevation there.
        self._goal_in_map: Optional[Tuple[float, float, float, float]] = None
        #: The run so far as T4Scenes (``driver.t4_scene``), while one runs.
        self._t4: Optional["LiveT4Scene"] = None
        self._scene_id: str = ""
        self._driver_samples: tuple[DriverSample, ...] = ()
        #: The highest speed the scenario lets the policy drive, m/s
        #: (:meth:`set_desired_speed`); ``None`` until it sets one.
        self._velocity_limit_mps: Optional[float] = None
        #: How far off its route the policy is asked to drive, m, positive to
        #: the left (:meth:`change_lane`), and the shift still being ramped in.
        self._lateral_offset_m: float = 0.0
        self._shift: Optional[_LateralShift] = None
        #: How far the ego has driven this run, m: what a shift is ramped over.
        self._odometer_m: float = 0.0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def turn_indicator(self) -> TurnIndicator:
        """The turn indicators lit at the policy's request (``NO_COMMAND``: none yet)."""
        return self._turn_indicator

    @property
    def config(self) -> DriverClientConfig:
        """Return the driver connection settings."""
        return self._config

    @property
    def client(self) -> BaseEgoDriverClient:
        """Return the driver client."""
        return self._client

    @property
    def handshake(self) -> Optional[BridgeHandshake]:
        """The handshake with the stack serving the policy's world, if there is one."""
        return self._handshake

    @property
    def is_initialized(self) -> bool:
        """``False`` until the bridged stack is ready and the run-up is over."""
        if self._handshake is not None and not self._handshake.ready:
            return False
        return self._warmup is None

    def route_to(
        self,
        world: "carla.World",
        goal: "Lanelet2Pose",
        *,
        initial_pose: Optional["CarlaWorldPose"] = None,
        ground_projection: Optional["GroundProjectionConfig"] = None,
        waypoints: Sequence["Lanelet2Pose"] = (),
    ) -> None:
        """Hand *goal* to the bridged stack's mission, and route the road ahead.

        The policy itself is given the road ahead rather than a destination, and
        the road ahead runs along the lanes of the route to *goal* (through
        *waypoints*): a turn the scenario asserts is the one the policy is
        shown, whichever lane the ego is nearest on the way.  Like a mission
        route it is fixed, from the ego's pose now, until *goal* is routed to
        again.  Without a route there -- no lane route reaches the goal -- it
        takes the first way at a fork, as it does without a goal.
        """
        start = initial_pose
        if start is None and self.actor is not None:
            from ..coordinate import CarlaWorldPose  # noqa: PLC0415

            start = CarlaWorldPose.from_carla_transform(self.actor.get_transform())
        if start is not None:
            from ..route.active import is_ego_stop  # noqa: PLC0415

            stop = is_ego_stop(goal)
            # A stop on a shoulder is pulled in to from the road beside it.
            placed = _stop_on_a_road(goal) if stop else goal
            self._route_stop_s = float(placed.s) if stop else None
            self._route_stop_offset_m = float(placed.t) if stop else 0.0
            self._to_stop_m = None
            if self._pulling_in:
                # Routed on before it got there: it does not leave with the
                # pull-in signal still on.
                self._pending_indicator = (TurnIndicator.DISABLE, "pull-in")
            self._pulling_in = False
            lanelet_ids = _route_lanelets(start, [*waypoints, goal])
            self._route_roads = None if lanelet_ids is None else _roads_of(lanelet_ids)
            self._route_lanelet_ids = lanelet_ids
            self._route_line = None
            self._route_line_tried = False
            if lanelet_ids is None:
                # No route to this goal: the one before it no longer holds.
                self._mission_route = None
        self._goal_in_map = _in_map_frame(goal)
        if self._handshake is not None:
            self._handshake.route_to(
                world, goal, initial_pose, ground_projection, waypoints
            )

    @property
    def carried_actor_ids(self) -> FrozenSet[int]:
        """What the run-up is moving, which the init phase's brakes must spare."""
        return (
            self._warmup.carried_actor_ids if self._warmup is not None else frozenset()
        )

    def set_initial_speeds(self, speeds_mps: Mapping[int, float]) -> None:
        """Keep each vehicle's initial speed, for the run-up to arrive at."""
        self._initial_speeds = dict(speeds_mps)

    @property
    def drive_count(self) -> int:
        """Number of ``drive`` calls made so far."""
        return self._drive_count

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_scenario_start(self, world: "carla.World") -> None:
        """Attach the cameras, open the driver session, and send the initial route.

        Raises:
            RuntimeError: If the ego actor has not been spawned yet.
        """
        actor = self.actor
        if actor is None:
            raise RuntimeError(
                "CarlaDriverEntity.on_scenario_start called before spawn()"
            )
        # A retried scenario runs this entity again: the policy's request to end
        # the attempt before does not end this one.
        self._reset_termination()
        # Nor does its clock or bookkeeping carry over: the new session starts
        # at simulation time 0 and asks the policy on its first tick, as the
        # first attempt did.
        self._sim_time_us = 0
        self._session_start_frame = None
        self._last_policy_time_us = None
        self._drive_count = 0
        self._plan_count = 0
        # The scenario's requests to the policy are kept: the init phase, which
        # runs before this, may have made them (a velocity limit by set_speed,
        # a lane change by lane_change). The last attempt's were dropped as it
        # ended (on_scenario_end), and so was its odometer: a lane change asked
        # for in the init phase counts its start_after_m from there, and the
        # ego drives nothing the odometer counts (no tick of the session) until
        # the scenario starts.
        self._pending_egomotion = []
        self._recorded_lidar = {}
        self._pose_history = {}
        self._camera_mounts = {}
        self._submitted_camera = {}
        self._t4_images = []
        self._plan_markers = DebugMarkers()
        if self._handshake is not None:
            # Before anything moves the ego: the mission is checked against
            # where it stands.
            self._handshake.start(
                actor, type(self).__name__, not self.attaches_to_existing_actor
            )

        self._rear_axle_offset_m = rear_axle_offset(
            actor, self._config.rear_axle_offset_m
        )
        logger.info(
            "Rear-axle offset for the rig origin: %.2f m", self._rear_axle_offset_m
        )
        set_ego_base_link(self._rear_axle_offset_m)

        self._attach_cameras(world, actor)
        self._world = world
        self._acceleration.reset()
        self._initial_speed_pending = None
        self._turn_indicator = TurnIndicator.NO_COMMAND
        self._pending_indicator = None
        # A new session: nothing of a previous run's plans or control state.
        self._control_output = None
        self._needs_active_control = False
        if self._follower is not None:
            # Work out the pedals from the ego's native CARLA vehicle physics.
            self._follower.powertrain = ChaosPowertrain.from_physics_control(
                actor.get_physics_control()
            )
            self._follower.reset()
        if self._lateral is not None:
            self._lateral.reset()
        self._warned_steer = False
        self._plan = Trajectory.empty()
        # The route line is drawn again, lazily, from the route's lanelets on this
        # run's map: where the ego was found along it is the previous run's.
        self._route_line = None
        self._route_line_tried = False

        # CARLA rebuilds the map object on every ``get_map()`` call, so the run's
        # one is taken (the MapManager's, when it holds one) and reused for the
        # rolling route walk.
        self._map = run_carla_map(world)

        if self._config.t4_scene:
            self._t4 = _live_t4_scene(self._config, self._rear_axle_offset_m)
            self._t4.start(world)
        if self._config.send_renderer_data:
            self._attach_lidars(world, actor)
            self._renderer = RendererDataBuilder(
                world, actor, self._config, map_id=self._write_map()
            )
        elif self._config.lidars or self._config.map_dir:
            logger.warning(
                "driver.lidars / driver.map_dir need send_renderer_data, which is off; "
                "the policy gets neither sweeps nor traffic lights"
            )
        # A T4 dataset of the run (t4.enabled) takes what the policy is sent
        # rather than rendering it again.
        offer_driver_sensors(self._rear_axle_offset_m)

        session_uuid = str(uuid.uuid4())
        #: What the run's T4Scenes are named: the session's.
        self._scene_id = session_uuid
        self._driver_samples = ()
        # The ego's steering, read off its physics control, its blueprint
        # and the session's timing: the egodriver contract carries none, so a
        # policy this run serves is lent them.
        steering = VehicleSteering.from_actor(actor)
        try:
            lend_type = getattr(self._client, "lend_vehicle_type", None)
            if callable(lend_type):
                lend_type(session_uuid, str(actor.type_id))
            # The session's timing: the period the policy is asked for plans
            # at, and the tick a hazard waits to be seen.
            lend_timing = getattr(self._client, "lend_session_timing", None)
            if callable(lend_timing):
                lend_timing(
                    session_uuid,
                    (self._planning_step_us or self._control_step_us) / _US_PER_S,
                    self._config.simulation_timestep_s,
                )
            # How far ahead road users are reported: road beyond it is
            # unseen, not empty (#3721).
            actor_range_m = self._config.actor_range_m
            lend_range = getattr(self._client, "lend_actor_range", None)
            if actor_range_m is not None and callable(lend_range):
                lend_range(session_uuid, actor_range_m)
            self._client.start_session(
                session_uuid,
                str(self._map.name),
                rear_axle_offset_m=self._rear_axle_offset_m,
                box=ego_box(actor, self._rear_axle_offset_m),
                steering=None if steering is None else steering.for_driver(),
            )
        except BaseException:
            # No session, so nothing feeds a dataset: do not leave the offer
            # standing for the next recording in this process.
            withdraw_driver_sensors()
            raise
        self._session_open = True

        if self._handshake is None:
            self._begin_driving(world, actor)

    def _begin_driving(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Start the run-up, or send the first route: the policy's first tick."""
        assert self._map is not None  # noqa: S101 - fetched when the session opened
        # The policy's clock reads 0 on this frame and counts from here.
        self._session_start_frame = int(world.get_snapshot().frame)
        if self._config.warmup_s > 0.0:
            # The ego leaves for its run-up before the first tick: its spawn
            # pose is where it arrives, not where its history begins.  Built on a
            # world ticked since anything froze a light: it reads is_frozen()
            # from the last tick, and would take over and thaw a newer freeze.
            self._warmup = PolicyWarmup(
                world,
                actor,
                self._map,
                self._config.warmup_s,
                self._initial_speeds,
                self._config.simulation_timestep_s,
            )
            self._pending_egomotion = []
            return
        if self._planning_step_us is not None:
            # The first live tick starts both clocks at zero. Sending the spawn
            # pose here would duplicate the first observation and route.
            return
        observation = self._ego_observation(actor)
        initial = self._initial_speeds.get(actor.id, 0.0)
        if initial > 0.0 and observation.speed_mps < initial:
            # The runner sets the ego going at its initial speed after this
            # frame, from standing (#2927): that jump is no acceleration of the
            # ego's, and differenced into the estimate it read as the envelope's
            # full acceleration on the first plan.
            self._initial_speed_pending = initial
        self._pending_egomotion = [observation]
        self._submit_route(actor, observation)

    def on_tick(self, world: "carla.World", elapsed: float) -> None:
        """Advance the driver loop by one simulation tick.

        Observations and a new plan or control are requested every
        ``policy_timestep_s``; the last response drives every simulation tick.
        """
        self._drive_tick(world, elapsed, actuate=True)

    def on_brake_release_tick(self, world: "carla.World") -> None:
        """Keep live T4Scene history continuous between warm-up and active driving."""
        if self._t4 is None:
            return
        if self._config.output_mode == "control":
            self._needs_active_control = True
        elif not self._config.carla_protocol:
            return
        self._drive_tick(world, 0.0, actuate=False)

    def _drive_tick(
        self, world: "carla.World", elapsed: float, *, actuate: bool
    ) -> None:
        actor = self.actor
        if actor is None or not self._session_open:
            return
        if self._config.output_mode == "control" and self.termination_requested:
            return
        if self._handshake is not None and not self._await_stack(world, actor):
            return

        self._advance_clock(world)
        self._advance_shift(actor)

        # The actor does not move within a tick, so one observation serves both the
        # policy step and the controller.
        observation = self._ego_observation(actor)
        self._pending_egomotion.append(observation)
        self._remember_pose(world, observation.pose, actor)
        self._record_tilt(world, actor)
        if self._t4 is not None:
            self._record_t4(world, elapsed, actor, observation)

        # A trajectory policy needs these history rows, but plans only while driving.
        if not actuate and self._config.output_mode == "trajectory":
            return

        # The tire angle Autoware's chain reads, once a tick (two wheel queries).
        steer = (
            self._measured_steer(actor, observation.speed_mps)
            if self._lateral is not None
            else 0.0
        )

        if actuate and self._needs_active_control:
            # The policy may have withheld control during the run-up. Ask on
            # the first tick where the command will actually drive the ego.
            if self._planning_step_us is None:
                self._last_policy_time_us = None
            self._needs_active_control = False
        step = self._policy_step()
        if step is not None:
            self._run_policy_step(actor, observation, steer, actuate=actuate, step=step)

        if not actuate:
            return

        # A control-only tick can be the first active tick. Keep the latest
        # explicit command from the run-up until then, unless superseded.
        if self._pending_indicator is not None and (
            self._config.output_mode != "control" or self._warmup is None
        ):
            self._show_turn_indicator(actor, *self._pending_indicator)
            self._pending_indicator = None

        if self._warmup is not None:
            # The policy plans, but the run-up carries the ego.
            self._warmup.advance()
            if self._warmup.done:
                self._warmup = None
                if self._config.output_mode == "control":
                    self._needs_active_control = True
                logger.info(
                    "Policy warm-up over after %d policy step(s)", self._drive_count
                )
            return
        if self._config.output_mode == "control":
            if self.termination_requested:
                return
            if self._control_output is None:
                if self._planning_step_us is not None and (
                    step is None or not step.control
                ):
                    # Before the first control step there is nothing to apply.
                    return
                raise RuntimeError(
                    "driver.output_mode=control requires a fresh ControlOutput "
                    "on each policy step after warm-up"
                )
            self._send_ackermann_control(
                actor,
                ackermann_control(
                    self._control_output,
                    positive_left=server_is_mini_carla(
                        default=self._configured_mini_carla
                    ),
                ),
            )
            return
        self._apply_control(actor, observation, steer)

    def _advance_clock(self, world: "carla.World") -> None:
        """Move the policy's clock on to this tick's simulation time.

        One tick on from the last, or -- when the world was ticked without
        this entity being told (the runner releases the brakes on ticks of
        its own between the wait for the ego and the scenario's first tick)
        -- as many as the world's frame has moved on since the session's
        start frame.  The camera frames and LiDAR sweeps are stamped by
        counting back from this clock in world frames, so it must read the
        frames' own time.  When it fell behind the frames, a frame rendered on
        a missed tick got a time earlier than frames already sent, or a
        negative one (#3414).  Time 0 is the session's start frame, so the
        brake-release ticks count: without a bridge or warm-up the clock reads
        the runner's elapsed time plus those ticks.  A world whose frame does
        not move (a test double) still gets one tick per call.
        """
        if self._planning_step_us is not None and self._last_policy_time_us is None:
            # The live history starts at the first observation, including run-up.
            self._session_start_frame = int(world.get_snapshot().frame)
            return
        tick_us = self._tick_us
        sim_time_us = self._sim_time_us + tick_us
        if self._session_start_frame is not None:
            frame = int(world.get_snapshot().frame)
            sim_time_us = max(
                sim_time_us, (frame - self._session_start_frame) * tick_us
            )
        self._sim_time_us = sim_time_us

    # ------------------------------------------------------------------
    # The scenario's requests, passed to the policy
    # ------------------------------------------------------------------

    def set_desired_speed(self, world: "carla.World", speed_kmh: float) -> None:
        """Hold the policy under *speed_kmh* from now on.

        Not a speed the ego is put at: the policy is told it as its velocity
        limit (``CarlaRendererData.velocity_limit_mps``), the way a scenario
        sets Autoware's, and drives to it by its own rules -- so a set_speed
        action's rate is a limit that rises at that rate, and 0 asks the policy
        to stop.  What it does with the limit is its own business: a policy
        that reads no such field drives as before.
        """
        del world
        self._velocity_limit_mps = max(0.0, float(speed_kmh)) / 3.6

    def change_lane(
        self,
        world: "carla.World",
        direction: "LaneChangeDirection",
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Ask the policy to drive one lane width off its route in *direction*.

        The policy is not steered: it is told how far off its route to drive
        (``CarlaRendererData.lateral_offset_m``), the way Autoware takes a
        lateral offset, and follows the route shifted by that as it follows
        the route -- keeping to its other rules, clear of other road users
        above all.  The offset moves one lane width (the ego's lane's, where it
        is now) after *start_after_m* of driving, in proportion to the distance
        driven over *lane_change_length_m*: at a steady speed, a steady
        lateral speed, ``speed * lane width / lane_change_length_m``.  ``0``
        moves it at once, and leaves the pace to the policy.  The route itself
        is not changed: a second change moves the offset on from where the
        first left it, and the offset stays until another moves it.

        Returns:
            ``True``: the policy is always asked
            (:meth:`~autoware_carla_scenario.traffic.TrafficBackend.change_lane`).
        """
        actor = self.actor
        width = _LANE_WIDTH_M
        carla_map = self._map
        if actor is not None and carla_map is not None:
            waypoint = carla_map.get_waypoint(actor.get_location())
            if waypoint is not None and float(waypoint.lane_width) > 0.0:
                width = float(waypoint.lane_width)
        del world
        sign = side_sign(direction.value)
        start = self._odometer_m + max(0.0, float(start_after_m))
        self._shift = _LateralShift(
            start_m=start,
            length_m=max(0.0, float(lane_change_length_m)),
            from_m=self._lateral_offset_m,
            to_m=self._lateral_offset_m + sign * width,
        )
        return True

    def lane_change_finished(self, world: "carla.World") -> bool:
        """Whether the offset asked for has been ramped all the way in.

        The request, not the ego: where the policy puts the ego is its own
        answer to it.
        """
        del world
        return self._shift is None

    def cancel_lane_change(self, world: "carla.World") -> None:
        """Stop moving the offset, and hold it where it has got to."""
        del world
        self._shift = None

    def _advance_shift(self, actor: "carla.Actor") -> None:
        """Count the distance driven this tick and move the offset with it."""
        velocity = actor.get_velocity()
        speed = math.hypot(float(velocity.x), float(velocity.y))
        self._odometer_m += speed * self._config.simulation_timestep_s
        shift = self._shift
        if shift is None:
            return
        self._lateral_offset_m = shift.offset_at(self._odometer_m)
        if shift.done(self._odometer_m):
            self._lateral_offset_m = shift.to_m
            self._shift = None

    def _await_stack(self, world: "carla.World", actor: "carla.Actor") -> bool:
        """Poll the bridged stack; whether the policy may drive on this tick.

        The tick the stack turns ready starts the policy (its run-up, or its first
        route), which then drives from the next one.  A stack that fails ends the run.
        """
        assert self._handshake is not None  # noqa: S101 - checked by the caller
        was_ready = self._handshake.ready
        reason = self._handshake.poll()
        if reason is not None:
            self._terminate(reason)
            return False
        if not self._handshake.ready:
            return False
        if not was_ready:
            self._begin_driving(world, actor)
            return False
        return True

    def on_scenario_end(self, world: "carla.World") -> None:
        """Close the driver session, the bridged stack and the cameras.

        Teardown failures are logged rather than raised so that one unreachable policy
        cannot abort the rest of the scenario cleanup.
        """
        withdraw_driver_sensors()
        clear_ego_base_link()
        if self._warmup is not None:
            # A dead server times out every freeze RPC: the session, the stack
            # and the sensors must still go.
            try:
                self._warmup.restore()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning(
                    "Failed to thaw the lights the warm-up froze", exc_info=True
                )
            finally:
                self._warmup = None
        if self._session_open:
            try:
                self._client.close_session()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning("Failed to close the driver session", exc_info=True)
            self._session_open = False
        if self._handshake is not None:
            self._handshake.close(type(self).__name__)

        for logical_id, camera in self._cameras:
            try:
                camera.destroy()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning("Failed to destroy camera %s", logical_id, exc_info=True)
        self._cameras = []
        for logical_id, lidar, _ in self._lidars:
            try:
                lidar.destroy()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning("Failed to destroy LiDAR %s", logical_id, exc_info=True)
        self._lidars = []
        self._world = None
        self._pending_egomotion = []
        self._map = None
        # Nor do the scenario's requests to this attempt's policy carry over to
        # the next one. They are dropped here, not when the next starts: its
        # init phase makes its own before the session opens.
        self._velocity_limit_mps = None
        self._lateral_offset_m = 0.0
        self._to_stop_m = None
        self._pulling_in = False
        self._shift = None
        # Nor does the distance it drove: the next attempt's init-phase lane
        # change is counted from where that one starts (#4611).
        self._odometer_m = 0.0
        if self._renderer is not None:
            # Where the walkers stood: no velocity measured across runs.
            self._renderer.reset()
        self._renderer = None
        self._t4 = None
        self._road_ahead = None
        self._control_output = None

        reason = self.termination_reason
        logger.info(
            "Driver session finished after %d policy step(s)%s",
            self._drive_count,
            f" ({reason})" if reason is not None else "",
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _attach_cameras(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Spawn and attach every configured camera to the ego actor."""
        from ..sensor.carla_camera import CarlaCameraSensor  # noqa: PLC0415

        # An F-theta lens's frames are no pinhole: Rerun gets no camera model
        # for them rather than a wrong one, as the T4 writer gets the lens's.
        lenses = {
            camera.logical_id
            for camera in self._config.cameras
            if camera.lens is not None
        }
        for logical_id, sensor_config in self._client.camera_sensor_configs():
            camera = CarlaCameraSensor(sensor_config)
            camera.attach(world, actor)
            self._cameras.append((logical_id, camera))
            self._camera_mounts[logical_id] = CameraMount(
                sensor_config.image_width,
                sensor_config.image_height,
                sensor_config.fov,
                (
                    sensor_config.position_x,
                    sensor_config.position_y,
                    sensor_config.position_z,
                ),
                (sensor_config.roll, sensor_config.pitch, sensor_config.yaw),
                pinhole=logical_id not in lenses,
            )
        logger.info("Attached %d driver camera(s) to the ego", len(self._cameras))

    def _attach_lidars(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Spawn and attach every configured LiDAR to the ego actor."""
        from ..sensor.carla_lidar import CarlaLidarSensor  # noqa: PLC0415

        for config in self._config.lidars:
            # Swept only on the ticks the policy reads it: the sweeps between
            # would be ray-cast for nobody.  Its logical id keeps its weather
            # noise apart from the other LiDARs' (#2018).
            lidar = CarlaLidarSensor(
                config,
                sweep_interval_s=self._config.policy_timestep_s,
                sensor_id=config.logical_id,
            )
            lidar.attach(world, actor)
            mount = sensor_pose_in_rig(
                config.position_x,
                config.position_y,
                config.position_z,
                config.roll,
                config.pitch,
                config.yaw,
                self._rear_axle_offset_m,
            )
            self._lidars.append((config.logical_id, lidar, mount))
        if self._lidars:
            logger.info("Attached %d driver LiDAR(s) to the ego", len(self._lidars))

    def _write_map(self) -> str:
        """Write the world's map for the policy (``map_dir``); its id, or ``""``.

        Unset, ``map_dir`` is the user cache's
        (:attr:`~.DriverClientConfig.map_directory`); ``false`` writes none.
        With T4Scenes, the run's Lanelet2 map they reference goes into the set
        too, as its ``t4`` format.

        Unset, on a platform roadgen is not a dependency on (Pyodide, the
        editor's preview), it writes none either, saying so once per process.

        Raises:
            RuntimeError: The map could not be written to the default
                directory: the error, naming ``driver.map_dir=false`` to run
                without a map. One named by ``driver.map_dir`` raises as it is.
        """
        directory = self._config.map_directory
        if directory is None or self._map is None:
            return ""
        if self._config.map_dir is not None:
            return self._export_map(directory)
        if self._no_roadgen_for_the_default_map():
            return ""
        try:
            return self._export_map(directory)
        except Exception as exc:
            raise RuntimeError(
                f"could not write the map {self._map.name} for the driver policy "
                f"to {directory}, driver.map_dir's default: {exc}. Set "
                "driver.map_dir to another directory, or driver.map_dir=false "
                "to run without a map (the policy then gets no traffic lights)"
            ) from exc

    def _no_roadgen_for_the_default_map(self) -> bool:
        """Whether the default map is skipped: roadgen, which converts it, is
        not installed, and nothing asks for a map (no ``lanelet2_path``, no
        ``t4_scene``), as on Pyodide, where it is no dependency (#3621)."""
        config = self._config
        if config.lanelet2_path is not None or config.t4_scene:
            return False
        if _driver_lanelet2_path(None) is not None and set(config.map_formats) <= {
            "lanelet2"
        }:
            # The run's own map is the set's: nothing for roadgen to convert.
            return False
        if importlib.util.find_spec("roadgen") is not None:
            return False
        global _WARNED_NO_ROADGEN
        if not _WARNED_NO_ROADGEN:
            _WARNED_NO_ROADGEN = True
            # Expected where roadgen has no build; a broken install elsewhere.
            log = logger.info if sys.platform == "emscripten" else logger.warning
            log(
                "roadgen is not installed, so the driver policy gets no map and "
                "no traffic lights (driver.map_dir is unset); install roadgen, "
                "or set driver.map_dir=false to say so"
            )
        return True

    def _export_map(self, map_dir: str) -> str:
        """Write the map set under *map_dir*; its id (:meth:`_write_map`)."""
        assert self._map is not None
        from ..driver.hdmap_export import MAP_FORMATS, export_map  # noqa: PLC0415

        lanelet2_path = _driver_lanelet2_path(self._config.lanelet2_path)
        local_offset = _given_map_offset(lanelet2_path)
        local_points = None if local_offset is None else _own_map_points()
        if self._t4 is not None and self._config.t4_scene_map == "map_set":
            # The scenes go on the set's Lanelet2 map: write the set without
            # them first, then again with the map they reference.
            plain = export_map(
                str(self._map.to_opendrive()),
                str(self._map.name),
                map_dir,
                ("lanelet2",),
                lanelet2_path=lanelet2_path,
                local_offset=local_offset,
                local_points=local_points,
            )
            self._t4.use_map(Path(map_dir) / plain / MAP_FORMATS["lanelet2"])
        resource = None if self._t4 is None else self._t4.map_resource
        map_id = export_map(
            str(self._map.to_opendrive()),
            str(self._map.name),
            map_dir,
            self._config.map_formats,
            lanelet2_path=lanelet2_path,
            local_offset=local_offset,
            local_points=local_points,
            t4_map=(
                None
                if resource is None
                else resource.SerializeToString(deterministic=True)
            ),
        )
        return map_id

    def _remember_pose(
        self, world: "carla.World", pose: Pose, actor: Optional["carla.Actor"] = None
    ) -> None:
        """Keep the ego's *pose* on this tick, for the sweeps taken on it: with
        *actor*, tilted by its pitch and roll (the policy's pose has its yaw
        alone), so that a recorded sweep is placed as the ego was (#2485)."""
        if not self._lidars:
            return
        frame = int(world.get_snapshot().frame)
        self._pose_history[frame] = pose if actor is None else self._tilted(pose, actor)
        # A sweep is at most an interval old when it is read (latest_sweep).
        oldest = frame - max(lidar.sweep_interval_ticks for _, lidar, _ in self._lidars)
        for old in [f for f in self._pose_history if f < oldest]:
            del self._pose_history[old]

    def _tilted(self, pose: Pose, actor: "carla.Actor") -> Pose:
        """*pose*, the rig's with the ego's yaw alone, with *actor*'s pitch and
        roll too: CARLA's rotation rebuilt right-handed is ``Rz(-yaw)
        Ry(-pitch) Rx(roll)``, turned about the actor's origin, from which the
        rig (the rear axle) is ``rear_axle_offset_m`` along the ego's x."""
        rotation = actor.get_transform().rotation
        tilt = Pose.from_axis_angle(1, -math.radians(rotation.pitch)) @ (
            Pose.from_axis_angle(0, math.radians(rotation.roll))
        )
        shift = Pose.from_xyz_yaw(self._rear_axle_offset_m, 0.0, 0.0, 0.0)
        return pose @ shift.inverse() @ tilt @ shift

    def _record_tilt(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Write the ego's pitch and roll on this tick into the run's
        recording, the cameras' parent there, when it records its cameras
        (``rerun.cameras``): the converter's ego pose has its yaw alone."""
        if not self._cameras:
            return
        recorder = active_recorder()
        if recorder is None or not recorder.records_cameras:
            return
        try:
            rotation = actor.get_transform().rotation
            recorder.log_ego_tilt(
                int(world.get_snapshot().frame),
                float(rotation.roll),
                float(rotation.pitch),
            )
        except Exception:  # noqa: BLE001 - a lost tilt must not stop the run
            logger.exception("recording the ego's pitch and roll failed")

    def _lidar_sweeps(self, pose: Optional[Pose] = None) -> List[LidarSweep]:
        """Every LiDAR's newest sweep, in the rig frame, stamped with when it was taken.

        A LiDAR sweeps once a policy step, which need not be this very tick: a
        sweep from an earlier tick carries that tick's time.  With *pose*, the
        ego's in the local frame, a run recording its LiDARs
        (``rerun.lidar``) is handed each new sweep too, on the ego's pose of the
        tick it was taken on (the one kept, with its pitch and roll; else
        *pose* for this tick's), and a T4 dataset of the run is fed it as taken
        on that tick (#950).  A sweep older than the poses kept is not
        recorded (logged at debug level); the policy still gets it.  A sweep
        taken before the policy's clock started (while a bridged stack was
        awaited) is left out, as if the LiDAR had none yet (#2477).
        """
        if not self._lidars or self._world is None:
            return []
        frame = int(self._world.get_snapshot().frame)
        tick_us = self._tick_us
        recorder = active_recorder() if pose is not None else None
        if recorder is not None and not recorder.records_lidar:
            recorder = None
        dataset = active_recording() if pose is not None else None
        sweeps = []
        for logical_id, lidar, mount in self._lidars:
            sweep = lidar.latest_sweep(frame)
            if sweep is None:
                continue
            if self._before_session(sweep[0]):
                # Taken before the policy's clock started: none to send.
                logger.debug(
                    "LiDAR %s's sweep of frame %d is from before the session",
                    logical_id,
                    sweep[0],
                )
                continue
            age_ticks = max(frame - sweep[0], 0)
            points = lidar_points_to_rig(sweep[1], mount)
            sweeps.append(
                pack_lidar_sweep(
                    logical_id,
                    self._sim_time_us - age_ticks * tick_us,
                    points,
                    mount.to_proto(),
                )
            )
            if recorder is not None and pose is not None:
                taken_pose = self._pose_history.get(sweep[0])
                if taken_pose is None and sweep[0] == frame:
                    taken_pose = pose
                if taken_pose is None:
                    logger.debug(
                        "no ego pose of frame %d for LiDAR %s's sweep; not recorded",
                        sweep[0],
                        logical_id,
                    )
                else:
                    self._record_lidar(
                        recorder, logical_id, sweep[0], points, taken_pose
                    )
            if dataset is not None:
                dataset.feed_lidar(frame, points, taken_on=sweep[0])
        return sweeps

    def _record_lidar(
        self,
        recorder: "SensorRecorder",
        logical_id: str,
        frame: int,
        points: "npt.NDArray[np.float32]",
        pose: Pose,
    ) -> None:
        """Write a sweep into the run's LiDAR recording, once (a sweep is read
        again on the ticks before the next)."""
        if self._recorded_lidar.get(logical_id) == frame:
            return
        self._recorded_lidar[logical_id] = frame
        try:
            recorder.log_sweep(
                logical_id, frame, points, pose.rotation_matrix, pose.position
            )
        except Exception:  # noqa: BLE001 - a lost sweep must not stop the run
            logger.exception("recording LiDAR %s's sweep failed", logical_id)

    def _ego_observation(self, actor: "carla.Actor") -> EgoObservation:
        """Return the ego's state at the current simulation time: its own
        motion as CARLA measures it, through the run-up as after it."""
        raw = ego_observation(actor, self._sim_time_us, self._rear_axle_offset_m)
        if self._initial_speed_pending is not None and raw.speed_mps > 0.0:
            # The first observation at the initial speed the runner set: the
            # estimate starts here, at zero, as a session that opened at that
            # speed would.
            self._initial_speed_pending = None
            self._acceleration.reset()
        return self._acceleration(raw)

    def _submit_route(self, actor: "carla.Actor", observation: EgoObservation) -> None:
        """Send the road ahead of the ego to the policy.

        The route is a rolling window: it is re-sent on every policy step so the policy
        always sees ``route_horizon_m`` of road ahead, rather than running off the end of
        a route computed once at spawn.  With ``send_ground_truth`` it also goes out as
        the reference trajectory, CARLA having no recorded drive to offer instead.
        """
        if self._map is None:
            return
        if (
            self._route_line is None
            and not self._route_line_tried
            and self._route_lanelet_ids
        ):
            centre = _route_line(
                self._map, self._route_lanelet_ids, stop_s=self._route_stop_s
            )
            # Made once a run: a route the map cannot draw is not tried again
            # each step.  The lanelets are kept for the next run's map.
            self._route_line_tried = True
            # The run records the route's lanes, their centre line; the
            # policy is shown the road to the stop, off it (#3564).
            self._mission_route = _mission_route(self._route_lanelet_ids, centre)
            self._route_line = _road_ahead_line(centre, self._route_stop_offset_m)
        waypoints = route_waypoints_in_rig(
            self._map,
            actor,
            observation.pose,
            horizon_m=self._config.route_horizon_m,
            resolution_m=self._config.route_resolution_m,
            route_roads=self._route_roads,
            route_line=self._route_line,
        )
        self._client.submit_route(self._sim_time_us, waypoints)
        line = self._route_line
        self._to_stop_m = (
            None
            if line is None or self._route_stop_offset_m == 0.0
            else max(line.length_m - line.progress_m, 0.0)
        )
        if self._t4 is not None:
            # The T4Scene's route is this road ahead, on the map's lanelets.
            self._road_ahead = (observation.pose, waypoints)
        if self._config.send_ground_truth and len(waypoints):
            self._client.submit_recording_ground_truth(
                self._sim_time_us,
                route_reference_trajectory(
                    waypoints,
                    self._sim_time_us,
                    self._planning_step_us or self._control_step_us,
                ),
            )

    def _policy_step(self) -> Optional[PolicyStep]:
        """Schedule one request for the union of the planning and control clocks."""
        now = self._sim_time_us
        period = self._control_step_us
        planning = self._planning_step_us
        if planning is None:
            if (
                self._last_policy_time_us is not None
                and now - self._last_policy_time_us < period
            ):
                return None
            return PolicyStep(
                plan=True,
                control=self._config.output_mode == "control",
                query_us=now + period,
            )
        plan = now % planning == 0
        control = now % period == 0
        if not (plan or control):
            return None
        next_us = now + min(planning - now % planning, period - now % period)
        return PolicyStep(plan=plan, control=control, query_us=next_us)

    def _run_policy_step(
        self,
        actor: "carla.Actor",
        observation: EgoObservation,
        steer: float,
        *,
        actuate: bool,
        step: PolicyStep,
    ) -> None:
        """Submit observations, ask the policy to plan, and cache the result
        (*steer*, the measured tire angle, for Autoware's chain)."""
        self._submit_camera_frames()
        self._submit_route(actor, observation)
        self._client.submit_egomotion_observation(self._pending_egomotion)
        self._pending_egomotion = []

        renderer_data, scene_anchor_ns, scene = self._renderer_data(observation, step)
        outcome = self._client.drive(self._sim_time_us, step.query_us, renderer_data)
        plan = outcome.trajectory
        indicator = outcome.turn_indicator
        # Both outputs use the same clock. A requested Scene may not be
        # available yet during the run-up. Never retain an unanchored plan.
        plan_anchor = scene_anchor_ns
        if plan_anchor is None and not self._config.t4_scene:
            plan_anchor = self._sim_time_us * 1000
        preroll = not actuate or self._warmup is not None
        if outcome.planning_output and not (preroll and plan_anchor is None):
            if not step.plan:
                raise RuntimeError(
                    "received PlanningOutput outside a scheduled planning step"
                )
            plan, planned_indicator = planning_output_to_local(
                outcome.planning_output,
                scene_anchor_ns=plan_anchor,
                time_now_us=self._sim_time_us,
                anchor=observation.pose,
            )
            # A separate light command overrides the planner's intent for this tick.
            if indicator == TurnIndicator.NO_COMMAND:
                indicator = planned_indicator
            # The follower drops the anchor to estimate a speed profile.
            if self._config.output_mode == "trajectory" and len(plan) < 3:
                raise ValueError(
                    "ACS trajectory tracking needs at least two future poses"
                )
        elif self._config.carla_protocol and self._config.output_mode == "trajectory":
            # A policy without enough history can withhold its plan. Match the
            # anchor-only trajectory the legacy wire returns in that case.
            plan = Trajectory([self._sim_time_us], [observation.pose])
        has_plan = self._config.output_mode != "control" or bool(len(plan))
        if has_plan:
            self._plan = plan
        if self._config.output_mode == "control":
            self._accept_control(outcome.control_output, step, scene_anchor_ns, actuate)
        if self._config.uses_carla_protocol and scene is not None:
            from ..t4_scene.decisions import DriverSample  # noqa: PLC0415

            sample = DriverSample(
                scene,
                outcome.planning_output,
                self._t4.local_map if self._t4 is not None else None,
            )
            # Recording can begin between decisions. Retain the input that
            # produced the held plan even after a control-only request.
            previous = self._driver_samples
            if not sample.plan and previous and previous[0].plan:
                self._driver_samples = (previous[0], sample)
            else:
                self._driver_samples = (sample,)
        if self._lateral is not None and len(plan):
            self._lateral.submit(
                plan,
                self._sim_time_us,
                observation.pose,
                observation.speed_mps,
                steer,
                float(observation.linear_acceleration[0]),
            )
        self._drive_count += 1
        if has_plan:
            self._plan_count += 1
            self._plan_markers = ego_plan_markers(
                plan,
                self._sim_time_us,
                self._plan_count,
                policy_name=outcome.policy_name,
                inference_seconds=outcome.inference_seconds,
                turn_indicator=indicator,
                debug_scalars=outcome.debug_scalars,
            )
        self._last_policy_time_us = self._sim_time_us
        if outcome.debug_scalars and self._drive_count % _DEBUG_LOG_INTERVAL == 0:
            logger.info(
                "[%s] step %d: %s",
                outcome.policy_name or "driver",
                self._drive_count,
                " ".join(
                    f"{key}={value:.3f}"
                    for key, value in sorted(outcome.debug_scalars.items())
                ),
            )

        if outcome.terminate_session and not self.termination_requested:
            # Keep the last target for the recorder. The tick stops before actuation.
            self._terminate("The driver policy requested session termination")

        if indicator == TurnIndicator.NO_COMMAND:
            indicator = self._pull_in_indicator()
        if indicator != TurnIndicator.NO_COMMAND:
            self._pending_indicator = (indicator, outcome.policy_name)

    def _pull_in_indicator(self) -> TurnIndicator:
        """The indicator for pulling in to a place to stop off the lane's
        centreline, when the policy asks for none this step.

        The road ahead eases over to such a place (:func:`_road_ahead_line`)
        rather than changing lanes, so a policy that signals lane changes and
        turns sees nothing to signal; a driver pulling in to the kerb -- to a
        bus stop, a shoulder -- signals that way, as Autoware's goal planner
        does. It is lit from :data:`_PULL_IN_SIGNAL_M` before the place and
        put out once the ego is there, or routed on before it got there.
        The policy's own commands win, and an indicator it has lit (and keeps
        with ``NO_COMMAND``) is not signalled over.
        """
        to_stop = self._to_stop_m
        if to_stop is None:
            return TurnIndicator.NO_COMMAND
        if to_stop <= _PULL_IN_ARRIVED_M:
            if self._pulling_in:
                self._pulling_in = False
                return TurnIndicator.DISABLE
            return TurnIndicator.NO_COMMAND
        if to_stop > _PULL_IN_SIGNAL_M:
            return TurnIndicator.NO_COMMAND
        side = (
            TurnIndicator.ENABLE_LEFT
            if self._route_stop_offset_m > 0.0
            else TurnIndicator.ENABLE_RIGHT
        )
        if self._turn_indicator == side:
            return TurnIndicator.NO_COMMAND
        if self._turn_indicator not in (
            TurnIndicator.NO_COMMAND,
            TurnIndicator.DISABLE,
        ):
            # A policy's NO_COMMAND keeps what it lit: a turn or a lane change
            # under way is not signalled over.
            return TurnIndicator.NO_COMMAND
        self._pulling_in = True
        return side

    def _accept_control(
        self,
        target: Optional[ControlOutput],
        step: PolicyStep,
        scene_anchor_ns: Optional[int],
        actuate: bool,
    ) -> None:
        """Hold across plan-only ticks. Never reuse a missed control decision."""
        if not step.control:
            if target is not None:
                raise RuntimeError(
                    "received ControlOutput outside a scheduled control step"
                )
            return
        self._control_output = None
        if target is None:
            return
        if scene_anchor_ns is not None:
            expected, clock = scene_anchor_ns, "current T4Scene anchor"
        elif not self._config.t4_scene:
            expected, clock = self._sim_time_us * 1000, "request time"
        elif self._warmup is None and actuate:
            raise RuntimeError(
                "cannot apply ControlOutput without the requested live T4Scene"
            )
        else:
            # An unanchored pre-roll command cannot be held into active driving.
            return
        if target.timestamp_ns != expected:
            raise RuntimeError(
                f"ControlOutput timestamp {target.timestamp_ns} ns does not match "
                f"the {clock} {expected} ns"
            )
        self._control_output = snapshot_control_output(target)

    def _show_turn_indicator(
        self, actor: "carla.Actor", requested: int, policy_name: str
    ) -> None:
        """Light the ego's turn indicators as the policy asks.

        Only the blinker bits change, so the rest of the ego's lights stay as they
        are; ``NO_COMMAND`` changes nothing.  Compared with what the ego shows,
        not with the last command: indicators a scenario set since are put back
        on the policy's next command, as ``docs/driver_interface.md`` says.
        """
        if requested == TurnIndicator.NO_COMMAND:
            return
        try:
            indicator = TurnIndicator(requested)
        except ValueError:
            logger.warning(
                "[%s] asked for turn indicator %d, which this runtime does not know; "
                "ignored",
                policy_name or "driver",
                requested,
            )
            return
        changed = indicator != self._turn_indicator
        self._turn_indicator = indicator
        if turn_indicators_of(actor) == _SHOWN[indicator.name]:
            return
        set_turn_indicators(actor, _SHOWN[indicator.name])
        if not changed:
            return
        logger.info(
            "[%s] step %d: turn indicator %s",
            policy_name or "driver",
            self._drive_count,
            indicator.name,
        )

    def _renderer_data(
        self, observation: EgoObservation, step: PolicyStep
    ) -> Tuple[bytes, Optional[int], Optional[t4_scene_pb2.T4Scene]]:
        """Return the CARLA ground-truth payload and the sent Scene's anchor.

        Empty when ``send_renderer_data`` is off.  Note that a policy cannot tell
        that apart from "nothing to report": both read as no traffic light and no
        other road users, so turning this off quietly weakens any policy that
        reasons about them.
        """
        if self._renderer is None:
            return b"", None, None
        sweeps = self._lidar_sweeps(observation.pose)
        scene = self._t4_scene(sweeps)
        anchor_ns = None
        if self._config.uses_carla_protocol and scene is not None:
            from ..t4_scene.decisions import scene_anchor_ns  # noqa: PLC0415

            anchor_ns = scene_anchor_ns(scene)
        payload = self._renderer.build(
            self._sim_time_us,
            observation.pose,
            lidar=sweeps,
            t4_scene=b"" if scene is None else scene.SerializeToString(),
            decisions=step if self._planning_step_us is not None else None,
            velocity_limit_mps=self._velocity_limit_mps,
            lateral_offset_m=self._lateral_offset_m,
        )
        return payload, anchor_ns, scene

    def _record_t4(
        self,
        world: "carla.World",
        elapsed: float,
        actor: "carla.Actor",
        observation: EgoObservation,
    ) -> None:
        """Add the tick to the run's T4Scenes, with what the policy is told of
        the ego then, and without the road users ``driver.actor_sensors``
        have it not see then: ``renderer_data.actors`` leaves them out too
        (#3534)."""
        from ..t4_scene.live import EgoExtras  # noqa: PLC0415

        assert self._t4 is not None  # noqa: S101 - checked by the caller
        steering: Optional[float]
        try:
            steering = _tire_steering_angle(actor)
        except Exception:  # noqa: BLE001 - the scene goes on without it
            steering = None
        unseen = (
            frozenset()
            if self._renderer is None
            else self._renderer.unseen_actor_ids(
                observation.pose, reach_m=self._t4.max_distance_m
            )
        )
        # A decision can outlive the run-up. Keep its anchor and subsequent
        # control samples on the same session clock across scenario time zero.
        if self._config.uses_carla_protocol:
            elapsed = observation.timestamp_us / _US_PER_S
        self._t4.record(
            world,
            elapsed,
            EgoExtras(
                acceleration_rig=observation.linear_acceleration[:2],
                angular_velocity=observation.angular_velocity[:3],
                tire_steering_angle=steering,
                velocity_rig=observation.linear_velocity[:2],
            ),
            unseen=unseen,
        )

    def _t4_scene(self, sweeps: Sequence[LidarSweep]) -> Optional[t4_scene_pb2.T4Scene]:
        """The run so far as a T4Scene, the current sweep (the first
        LiDAR's, none when it has none this step) on its last row; ``None``
        without ``driver.t4_scene``."""
        if self._t4 is None:
            return None
        points = None
        age_ns = 0
        # The first LiDAR's by its id: *sweeps* leaves out a LiDAR with no
        # sweep this step, so sweeps[0] may be another's (#2593).
        first_id = self._lidars[0][0] if self._lidars else None
        sweep = next((taken for taken in sweeps if taken.logical_id == first_id), None)
        if sweep is not None:
            import numpy as np  # noqa: PLC0415

            points = np.frombuffer(sweep.points_xyzi, dtype="<f4").reshape(-1, 4)
            age_ns = (self._sim_time_us - int(sweep.timestamp_us)) * 1000
        sent = self._road_ahead_in_map()
        road_ahead = None if sent is None else sent[0]
        return self._t4.scene(
            self._scene_id,
            lidar_points=points,
            lidar_age_ns=age_ns,
            camera_images=self._t4_camera_images(),
            road_ahead=road_ahead,
            road_ahead_origin=None if sent is None else sent[1],
            goal_pose=(
                _far_end(road_ahead)
                if self._config.t4_scene_goal == "road_ahead"
                else self._goal_in_map
            ),
        )

    def _t4_camera_images(self) -> List["CameraImage"]:
        """The camera images new on this step, for its T4Scene."""
        if not self._t4_images or self._world is None:
            return []
        from ..t4_scene.live import CameraImage  # noqa: PLC0415
        from ..t4_settings import camera_channel  # noqa: PLC0415

        frame = int(self._world.get_snapshot().frame)
        tick_ns = self._tick_us * 1000
        return [
            CameraImage(
                name=camera_channel(logical_id),
                image_bgr=image,
                age_ns=max(frame - rendered, 0) * tick_ns,
            )
            for logical_id, rendered, image in self._t4_images
        ]

    def _road_ahead_in_map(self) -> Any:
        """The road ahead last sent and where the ego then was, ``(N, 2)`` and
        ``(2,)`` in Autoware's ``map`` frame; ``None`` before one was.

        Both as the egodriver observations carry them -- in single precision
        -- which is what a policy reading those walked the lanelets with: two
        lanelets meeting at a join are a micrometre apart there, and which the
        walk takes turns on the rounding.
        """
        if self._road_ahead is None or not len(self._road_ahead[1]):
            return None
        import numpy as np  # noqa: PLC0415

        from ..coordinate.map_manager import MapManager  # noqa: PLC0415

        pose, waypoints = self._road_ahead
        told = Pose.from_proto(pose.to_proto())
        rig = np.asarray(waypoints, dtype=np.float32).astype(np.float64)
        # The local frame is CARLA's with y flipped; the map's adds its offset.
        offset = np.asarray(MapManager.get_instance().mgrs_offset, dtype=np.float64)
        points = told.transform_points(rig)[:, :2] + offset
        return points, told.position[:2] + offset

    def _submit_camera_frames(self) -> None:
        """Encode and send each camera's newest frame, stamped with when it was
        rendered.

        A camera slower than the policy, or one whose frames fall on the other
        ticks, renders before the policy step: such a frame carries its own
        tick's time, goes into the recording under its own frame, and is fed
        to the dataset as rendered on it.  A frame already sent on an earlier
        step is not sent again, and one rendered before the policy's clock
        started (while a bridged stack was awaited) not at all: the camera
        then has no frame for the step (#2477).
        """
        self._t4_images = []
        if not self._cameras or self._world is None:
            return
        frame = int(self._world.get_snapshot().frame)
        tick_us = self._tick_us
        for logical_id, camera in self._cameras:
            latest = camera.latest_image(frame)
            if latest is None:
                logger.debug("No frame available from camera %s", logical_id)
                continue
            rendered, image = latest
            if self._before_session(rendered):
                # Rendered before the policy's clock started: as if the camera
                # had no frame yet.
                logger.debug(
                    "No frame available from camera %s since the session started",
                    logical_id,
                )
                continue
            if self._submitted_camera.get(logical_id) == rendered:
                continue
            self._submitted_camera[logical_id] = rendered
            if self._config.t4_scene_cameras:
                self._t4_images.append((logical_id, rendered, image))
            encoded = encode_frame_jpeg(image, self._config.image_quality)
            if encoded is None:
                continue
            rendered_us = self._sim_time_us - max(frame - rendered, 0) * tick_us
            self._client.submit_image_observation(
                logical_id,
                rendered_us,
                rendered_us,
                encoded,
            )
            self._record_camera(logical_id, rendered, encoded)
            dataset = active_recording()
            if dataset is not None:
                dataset.feed_camera_jpeg(frame, logical_id, encoded, taken_on=rendered)

    def _before_session(self, frame: int) -> bool:
        """Whether *frame* was rendered before the policy's clock started, on
        which it would carry a negative time (#2477)."""
        return self._session_start_frame is not None and (
            frame < self._session_start_frame
        )

    def _record_camera(self, logical_id: str, frame: int, encoded: bytes) -> None:
        """Write a frame the policy got, rendered on *frame*, into the run's
        recording, when it records its cameras (``rerun.cameras``)."""
        recorder = active_recorder()
        mount = self._camera_mounts.get(logical_id)
        if recorder is None or not recorder.records_cameras or mount is None:
            return
        try:
            recorder.log_camera_frame(logical_id, frame, encoded, mount)
        except Exception:  # noqa: BLE001 - a lost frame must not stop the run
            logger.exception("recording camera %s's frame failed", logical_id)

    def _measured_steer(self, actor: "carla.Actor", speed_mps: float) -> float:
        """The ego's tire angle, rad, positive left: CARLA's front wheels', else
        the angle the last command asked for at *speed_mps*."""
        try:
            angle = _tire_steering_angle(actor)
        except Exception:  # noqa: BLE001 - a carried or fake actor has no wheels
            angle = float("nan")
        if math.isfinite(angle):
            return angle
        steer = float(actor.get_control().steer)
        # CARLA steers positive right; the rig frame is positive left.
        assert self._follower is not None  # noqa: S101 - lateral tracking only
        return -self._follower.steer_angle(steer, speed_mps)

    def _apply_control(
        self, actor: "carla.Actor", observation: EgoObservation, steer: float
    ) -> None:
        """Track the plan and push the resulting control to CARLA.

        With Autoware's chain, the plan tracked is the trajectory it published
        (its speeds and accelerations too, with the TSO), and the steering is
        the MPC's, from the measured tire angle *steer*.  Until the chain has
        published its first plan, a moving ego tracks the policy's own (in the same
        local frame), so a spawn at speed is not braked; one at rest is held.
        """
        assert self._follower is not None  # noqa: S101 - trajectory mode only
        now_us = observation.timestamp_us
        plan = self._plan
        velocities: Optional[List[float]] = None
        accelerations: Optional[List[float]] = None
        chain = self._lateral
        if chain is not None:
            published = chain.published(now_us)
            if published is None:
                moving = (
                    abs(observation.speed_mps)
                    > self._follower.config.stopped_state_entry_vel
                )
                if not moving:
                    plan = Trajectory.empty()
            else:
                plan = published.trajectory
                velocities = published.velocities
                accelerations = published.accelerations
        self._follower.follow_wheel_grip(actor)
        self._follower.follow_steering(actor)
        self._follower.follow_pitch(actor)
        command = self._follower.step(
            plan,
            observation.pose,
            observation.speed_mps,
            self._config.simulation_timestep_s,
            yaw_rate_rps=float(observation.angular_velocity[2]),
            now_us=now_us,
            gear=int(actor.get_control().gear),
            plan_velocities_mps=velocities,
            plan_accelerations_mps2=accelerations,
        )
        if chain is not None:
            angle = chain.step(now_us, observation.pose, observation.speed_mps, steer)
            if angle is not None and math.isfinite(angle):
                # Rig frame positive left; CARLA steers positive right.
                command = dataclasses.replace(
                    command,
                    steer=-self._follower.steer_command(angle, observation.speed_mps),
                )
            elif angle is not None and not self._warned_steer:
                self._warned_steer = True
                logger.warning(
                    "The MPC's steering angle at %d us is not finite; the ego "
                    "steers by pure pursuit instead (logged once a run)",
                    now_us,
                )
        actor.apply_control(command.to_carla_control())

    def debug_markers(self) -> DebugMarkers:
        """The policy's current plan, as a line along the road, carrying the
        plan itself (:class:`~autoware_carla_scenario.ego_plan.PlanMarkers`)."""
        return self._plan_markers

    def driver_samples(self) -> tuple[DriverSample, ...]:
        """Original CDI evidence before reducing a plan to geometry for rendering."""
        return self._driver_samples

    def debug_control_output(self) -> Optional["ControlOutput"]:
        """The most recent control target, independent of plan updates."""
        return self._control_output

    def mission_route(self) -> Optional[EgoRoute]:
        """The route the road ahead runs along, from the first time it is sent
        and anew after each :meth:`route_to`; ``None`` without one."""
        return self._mission_route

    def debug_state(self) -> Dict[str, float]:
        """Return a snapshot of the loop's state, for tests and debugging
        (nothing in the framework logs it)."""
        return {
            "sim_time_us": float(self._sim_time_us),
            "drive_count": float(self._drive_count),
            "plan_length": float(len(self._plan)),
            "rear_axle_offset_m": self._rear_axle_offset_m,
            "turn_indicator": float(self._turn_indicator),
        }


def _route_lanelets(
    start: "CarlaWorldPose", stops: Sequence["Lanelet2Pose"]
) -> Optional[List[int]]:
    """The lanelets of the lane route from *start* through *stops*, in order.

    They are :func:`~autoware_carla_scenario.odd.route_plan.route_lanelets`'s,
    the route the ODD plans for the scenario -- from the road beside the
    ego where it starts on a shoulder (:func:`_on_a_road`), which the ODD's
    has no route from.  ``None``, said once, when a stop
    is on no lane route from the one before or the map cannot answer.
    """
    from ..coordinate import to_lanelet2  # noqa: PLC0415
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..odd.route_plan import (  # noqa: PLC0415
        PlannedRoute,
        RouteError,
        route_lanelets,
    )

    *via, goal = stops
    try:
        mm = MapManager.get_instance()
        origin = to_lanelet2(start)
        try:
            origin = _on_a_road(origin, mm)
        except Exception:  # noqa: BLE001 -- routed from where it is, as before
            logger.debug(
                "Could not find the road beside the ego's start", exc_info=True
            )
        try:
            # Stops on a shoulder are routed to abreast of them on the road.
            via = [_on_a_road(pose, mm) for pose in via]
            goal = _on_a_road(goal, mm)
        except Exception:  # noqa: BLE001 -- routed to as given, as before
            logger.debug(
                "Could not find the road beside the ego's stops", exc_info=True
            )
        try:
            across = _across_at_once(origin, via[0] if via else goal, mm)
        except Exception:  # noqa: BLE001 -- routed as before, the change made later
            logger.debug("Could not route the ego across at once", exc_info=True)
            across = None
        if across is not None:
            via = [across, *via]
        route = PlannedRoute(start=origin, goal=goal, via=via)
        lanelets = route_lanelets(route, mm.lanelet_map, mm.routing_graph)
        return [int(lanelet.id) for lanelet in lanelets]
    except RouteError as error:
        logger.warning(
            "No lane route to the goal (%s): the policy's road ahead takes the "
            "first way at a fork",
            error,
        )
    except Exception:
        logger.warning(
            "Could not route the policy's road ahead to the goal: it takes the "
            "first way at a fork",
            exc_info=True,
        )
    return None


def _roads_of(lanelet_ids: List[int]) -> Optional[Set[str]]:
    """The OpenDRIVE roads of a lanelet route,
    :func:`~autoware_carla_scenario.coordinate.route_road_ids`': those outside
    the junctions, which say which way each is crossed; ``None`` when the map
    cannot answer."""
    from ..coordinate import route_road_ids  # noqa: PLC0415

    try:
        return set(route_road_ids(lanelet_ids))
    except Exception:
        logger.warning(
            "Could not read the roads of the route to the goal: the policy's road "
            "ahead takes the first way at a fork",
            exc_info=True,
        )
        return None


#: How far ahead of the ego (metres) the route lanelet beside it is routed
#: through, for an ego spawned beside its route (:func:`_across_at_once`).
_ACROSS_AHEAD_M = 1.0


def _on_a_road(origin: "Lanelet2Pose", mm: Any) -> "Lanelet2Pose":
    """*origin*, or, where the routing graph has no way on from its lanelet
    -- a road shoulder, which the traffic rules give no vehicle passage
    along -- the point abreast of it on the road lanelet beside it, which
    the route then starts from (or goes through, or ends at), its ``t`` how
    far left of that lanelet's centreline *origin* is.

    An ego that starts parked on a shoulder had no lane route to its goal
    at all: the road ahead took the first way at every fork, never ending
    at the goal. From the lane beside it the route is one it is a lane off,
    as a mission planner plans it, and the policy signals and pulls out
    onto it (:func:`_from_the_route_lane`). The lanelet beside is the one
    sharing the shoulder's left or right bound, else the nearest within
    :data:`_ONTO_THE_ROAD_M`, of those running the ego's way there (not
    the oncoming lane across a median shoulder); *origin* itself when there
    is none.

    A goal on a shoulder -- pulling in there to stop -- had no route to it
    either. The route ends abreast of it on the road; where the goal is a
    place the ego stops (``route.ego_stops``), the road ahead eases over by
    ``t`` into the shoulder to stop there (:func:`_road_ahead_line`, as at a
    place to stop off the centreline).
    """
    import lanelet2  # noqa: PLC0415

    from ..coordinate import Lanelet2Pose  # noqa: PLC0415

    layer = mm.lanelet_map.laneletLayer
    passable = mm.routing_graph.passableLaneletSubmap().laneletLayer
    if passable.exists(int(origin.lanelet_id)):
        return origin
    here = layer[origin.lanelet_id]
    geometry = lanelet2.geometry
    centre = geometry.to2D(here.centerline)
    on_centre = geometry.interpolatedPointAtDistance(centre, float(origin.s))
    tangent = _tangent(centre, float(origin.s))
    t = float(getattr(origin, "t", 0.0) or 0.0)
    point = type(on_centre)(
        on_centre.x - t * math.sin(tangent), on_centre.y + t * math.cos(tangent)
    )
    heading = tangent + float(getattr(origin, "heading", 0.0) or 0.0)

    def along(lanelet: Any) -> bool:
        """Whether *lanelet* runs the ego's way where it is abreast of it --
        and it is abreast of it: past either end the offset read off it
        would be the distance to that end, not across."""
        line = geometry.to2D(lanelet.centerline)
        at = geometry.toArcCoordinates(line, point).length
        if not -_ABREAST_M <= at <= geometry.length(line) + _ABREAST_M:
            return False
        turn = _tangent(line, at) - heading
        return math.cos(turn) > 0.0

    bounds = {abs(int(here.leftBound.id)), abs(int(here.rightBound.id))}
    beside = [
        lanelet
        for lanelet in passable
        if bounds & {abs(int(lanelet.leftBound.id)), abs(int(lanelet.rightBound.id))}
        and along(lanelet)
    ]
    if not beside:
        beside = [
            lanelet
            for distance, lanelet in geometry.findNearest(passable, point, 8)
            if distance <= _ONTO_THE_ROAD_M and along(lanelet)
        ]
    if not beside:
        return origin
    road = min(
        beside, key=lambda lanelet: geometry.distance(geometry.to2D(lanelet), point)
    )
    line = geometry.to2D(road.centerline)
    arc = geometry.toArcCoordinates(line, point)
    s = min(max(arc.length, 0.0), geometry.length(line))
    return Lanelet2Pose(lanelet_id=int(road.id), s=s, t=float(arc.distance))


def _stop_on_a_road(goal: "Lanelet2Pose") -> "Lanelet2Pose":
    """*goal*, a place the ego stops, on the road the route ends on
    (:func:`_on_a_road`): *goal* itself when it is on one, or the map cannot
    say."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    try:
        return _on_a_road(goal, MapManager.get_instance())
    except Exception:  # noqa: BLE001 -- the stop as given, as before
        logger.debug("Could not find the road beside the ego's stop", exc_info=True)
        return goal


def _tangent(line: Any, s: float) -> float:
    """The heading (radians) of the 2D *line* at *s* metres along it."""
    import lanelet2  # noqa: PLC0415

    geometry = lanelet2.geometry
    length = geometry.length(line)
    a = geometry.interpolatedPointAtDistance(line, min(max(s - 0.5, 0.0), length))
    b = geometry.interpolatedPointAtDistance(line, min(max(s + 0.5, 0.0), length))
    return math.atan2(b.y - a.y, b.x - a.x)


#: How far (metres) past either end of a lanelet a point still counts as
#: abreast of it (:func:`_on_a_road`): a lanelet's ends meet the next's.
_ABREAST_M = 0.5


#: How far (metres) off a shoulder the road lanelet its route starts from
#: may be, when none shares a bound with it (:func:`_on_a_road`).
_ONTO_THE_ROAD_M = 5.0


def _across_at_once(
    origin: "Lanelet2Pose", stop: "Lanelet2Pose", mm: Any
) -> Optional["Lanelet2Pose"]:
    """A stop to route through first, abreast of *origin* (the ego) on the lane
    beside it: for an ego spawned beside its route (``route.ego_spawn_d_lane``),
    whose first stop *stop* the lane beside it leads on to and its own lane
    does not.

    The shortest path changes lanes anywhere the lanes run side by side, as
    likely at their far end as at the ego, and a route that moves across
    further on is driven along as it bends, never signalled. Through this
    stop it changes lanes at the start, which :func:`_from_the_route_lane`
    shows the policy as the route's lane from the start: the policy sees
    itself a lane off it, signals and moves across (#4166). ``None`` when
    the ego is on its route's lane, or the map relates no such lane.
    """
    import lanelet2  # noqa: PLC0415

    from ..coordinate import Lanelet2Pose  # noqa: PLC0415

    layer = mm.lanelet_map.laneletLayer
    graph = mm.routing_graph
    here = layer[origin.lanelet_id]
    target = int(stop.lanelet_id)

    def leads_to(lanelet: Any) -> bool:
        return int(lanelet.id) == target or any(
            int(f.id) == target for f in graph.following(lanelet)
        )

    if leads_to(here):
        return None
    for beside in (graph.left(here), graph.right(here)):
        if beside is None or not leads_to(beside):
            continue
        geometry = lanelet2.geometry
        point = geometry.interpolatedPointAtDistance(
            geometry.to2D(here.centerline), origin.s
        )
        s = geometry.toArcCoordinates(geometry.to2D(beside.centerline), point).length
        s += _ACROSS_AHEAD_M
        if int(beside.id) == target and s >= float(stop.s):
            return None
        if s >= _lanelet_length(beside):
            return None
        return Lanelet2Pose(lanelet_id=int(beside.id), s=max(s, 0.0))
    return None


#: How far (metres) before the end of a route's last lanelet the road ahead
#: is walked on from: at its very end CARLA may find the ego on the next road
#: already, a junction's mouth where its lanes overlap.
_ROUTE_END_BACK_M = 0.5


#: How far (metres) before a place to stop off the lane's centreline
#: (``route.ego_stops``' ``offset``) the road ahead starts easing over to it:
#: a metre over, as a bus pulls in to its stop, in about the length of three
#: buses.
_STOP_LEAD_IN_M = 20.0

#: How far (metres) before a place to stop off the lane's centreline the
#: ego signals that it pulls in to it (:meth:`CarlaDriverEntity._pull_in_indicator`):
#: the lead-in, and about 3 s before it at a town speed.
_PULL_IN_SIGNAL_M = _STOP_LEAD_IN_M + 10.0

#: How near (metres, along the road ahead) the place the ego counts as
#: there, its pull-in signal put out: it comes to rest a little short of
#: the road ahead's end.
_PULL_IN_ARRIVED_M = 3.0


def _road_ahead_line(
    centre: Optional[RouteLine], stop_offset_m: float
) -> Optional[RouteLine]:
    """The line the road ahead runs along: *centre*, the route's lanes' centre
    line, eased over to *stop_offset_m* off it (positive to the left) along
    the :data:`_STOP_LEAD_IN_M` before its end, where the route ends at a
    place to stop off the centreline (``route.ego_stops``, #3564).  *centre*
    itself without an offset."""
    if centre is None or stop_offset_m == 0.0:
        return centre
    return centre.eased_off(stop_offset_m, _STOP_LEAD_IN_M)


def _route_line(
    carla_map: "carla.Map", lanelet_ids: List[int], *, stop_s: Optional[float] = None
) -> Optional[RouteLine]:
    """The centre line of *lanelet_ids*' lanes in the local frame, with the
    CARLA lane point to walk on from at its end; ``None``, said once, when the
    map cannot draw it.  With *stop_s* the line ends there on the last
    lanelet, and has no lane point to walk on from: the road ahead ends at a
    place to stop (``route.ego_stops``)."""
    from ..coordinate import Lanelet2Pose, to_carla_location  # noqa: PLC0415
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import map_xy_to_carla  # noqa: PLC0415

    try:
        mm = MapManager.get_instance()
        points: List[Tuple[float, float, float]] = []
        groups = _abreast_groups(lanelet_ids, mm.routing_graph, mm.lanelet_map)
        for group in _from_the_route_lane(groups):
            for px, py, pz in _across(group, mm.lanelet_map):
                x, y = map_xy_to_carla(px, py, mm.mgrs_offset)
                # The local frame is CARLA's with y flipped (to_local_vector).
                points.append((x, -y, pz - mm.z_offset))
        line = RouteLine(points)
        if len(line.points) < 2:
            return None
        last = lanelet_ids[-1]
        length = _lanelet_length(mm.lanelet_map.laneletLayer[last])
        if stop_s is not None:
            line.cut_at(line.length_m - max(length - stop_s, 0.0))
            return line if len(line.points) >= 2 else None
        line.end = carla_map.get_waypoint(
            to_carla_location(Lanelet2Pose(last, max(length - _ROUTE_END_BACK_M, 0.0)))
        )
        return line
    except Exception:
        logger.warning(
            "Could not draw the route to the goal: the policy's road ahead follows "
            "the lane it is on, taking the route's way at a fork",
            exc_info=True,
        )
        return None


#: The share of a lane change's lanelets at either end driven straight on its
#: own lane: the move across is made over the middle of them.
_LANE_CHANGE_MARGIN = 0.15

#: Points per lanelet where a route's line moves across onto a lane beside.
_LANE_CHANGE_SAMPLES = 40


def _abreast_groups(
    lanelet_ids: Sequence[int], routing_graph: Any, lanelet_map: Any
) -> List[List[int]]:
    """*lanelet_ids* in runs of lanelets side by side: a lanelet that is not
    one the one before leads on to is a lane change onto it (the lane route
    is made with lane changes allowed), and joins that one's run."""
    layer = lanelet_map.laneletLayer
    groups: List[List[int]] = []
    for lanelet_id in lanelet_ids:
        if groups:
            following = {
                int(f.id) for f in routing_graph.following(layer[groups[-1][-1]])
            }
            if int(lanelet_id) not in following:
                groups[-1].append(int(lanelet_id))
                continue
        groups.append([int(lanelet_id)])
    return groups


def _from_the_route_lane(groups: List[List[int]]) -> List[List[int]]:
    """*groups* (:func:`_abreast_groups`) with a lane change at the start of
    the route dropped onto its last lane: an ego that starts beside its route
    (``route.ego_spawn_d_lane``) is shown the road ahead on the route's own
    lane from the start, so the policy sees itself a lane off it and changes
    lanes as a driver does -- signalling first (the STL driver lights the
    indicator and holds the move for ``Signalling.lane_change_lead_s``). A
    line that drifts across over the lanelets' length could not be told from
    a bend. Lane changes further on still move across (:func:`_across`)."""
    if groups and len(groups[0]) > 1:
        return [groups[0][-1:], *groups[1:]]
    return groups


def _at_fraction(
    points: Sequence[Tuple[float, float, float]], stations: Sequence[float], u: float
) -> Tuple[float, float, float]:
    """The point *u* (0 to 1) of the way along the line through *points*."""
    target = u * stations[-1]
    for i in range(len(points) - 1):
        if target <= stations[i + 1] or i == len(points) - 2:
            along = stations[i + 1] - stations[i]
            f = (
                0.0
                if along <= 0
                else min(max((target - stations[i]) / along, 0.0), 1.0)
            )
            (x0, y0, z0), (x1, y1, z1) = points[i], points[i + 1]
            return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), z0 + f * (z1 - z0))
    return points[-1]


def _across(group: Sequence[int], lanelet_map: Any) -> List[Tuple[float, float, float]]:
    """The map-frame line of a run of lanelets: one lanelet's centreline, or,
    across lanelets side by side, a line from the first's centreline onto the
    last's, moving over between them along the middle of their length rather
    than jumping back to where the next one starts (#3520)."""
    layer = lanelet_map.laneletLayer
    lines = []
    for lanelet_id in group:
        pts = [(p.x, p.y, p.z) for p in layer[lanelet_id].centerline]
        stations = [0.0]
        for a, b in zip(pts, pts[1:]):
            stations.append(stations[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        lines.append((pts, stations))
    if len(lines) == 1:
        return list(lines[0][0])
    out: List[Tuple[float, float, float]] = []
    steps = _LANE_CHANGE_SAMPLES * (len(lines) - 1)
    for k in range(steps + 1):
        u = k / steps
        w = min(
            max((u - _LANE_CHANGE_MARGIN) / (1.0 - 2.0 * _LANE_CHANGE_MARGIN), 0.0), 1.0
        )
        f = (w * w * (3.0 - 2.0 * w)) * (len(lines) - 1)
        j = min(int(f), len(lines) - 2)
        t = f - j
        a = _at_fraction(*lines[j], u)
        b = _at_fraction(*lines[j + 1], u)
        out.append(
            (
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            )
        )
    return out


def _mission_route(lanelet_ids: Sequence[int], line: Optional[RouteLine]) -> EgoRoute:
    """*lanelet_ids*' route as the run records it: *line*'s points back in
    CARLA's world frame (the local frame is CARLA's with y flipped), none when
    the map could not draw it."""
    points = () if line is None else tuple((x, -y, z) for x, y, z in line.points)
    return EgoRoute(tuple(int(i) for i in lanelet_ids), points)


def _lanelet_length(lanelet: Any) -> float:
    """*lanelet*'s centre line length in plan view."""
    points = [(p.x, p.y) for p in lanelet.centerline]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _in_map_frame(
    pose: "Lanelet2Pose",
) -> Optional[Tuple[float, float, float, float]]:
    """*pose* as ``(x, y, yaw, z)`` in Autoware's ``map`` frame, a T4Scene's
    -- ``z`` the elevation of its lanelet's centre line there, the frame the
    scene's ego poses carry theirs in; ``None`` when the map cannot place
    it."""
    from ..coordinate import to_map_frame  # noqa: PLC0415

    try:
        placed = to_map_frame(pose)
    except Exception:  # noqa: BLE001 - a scene goes on without its goal
        logger.debug("Could not place the goal in the map frame", exc_info=True)
        return None
    yaw = placed.yaw()
    return (
        float(placed.position.x),
        float(placed.position.y),
        yaw,
        float(placed.position.z),
    )


#: A goal's heading is taken over at least this much road, so a last point
#: duplicated (or nearly) by the walk's sampling cannot spin it.
_GOAL_HEADING_SPAN_M = 0.5


def _far_end(points: Any) -> Optional[Tuple[float, float, float]]:
    """``(x, y, yaw)`` at the far end of a road's ``(N, 2)`` points, heading
    along its last ``_GOAL_HEADING_SPAN_M``; ``None`` for a road shorter.
    The road is planar, so a scene puts this goal at the ego's elevation."""
    if points is None or not len(points):
        return None
    end = points[-1]
    for before in points[-2::-1]:
        if math.hypot(end[0] - before[0], end[1] - before[1]) >= _GOAL_HEADING_SPAN_M:
            yaw = math.atan2(end[1] - before[1], end[0] - before[0])
            return (float(end[0]), float(end[1]), yaw)
    return None


def _live_t4_scene(
    config: DriverClientConfig, rear_axle_offset_m: float
) -> "LiveT4Scene":
    """The run's T4Scenes, as ``driver.t4_scene*`` asks for them."""
    from ..t4_scene.live import LiveT4Scene  # noqa: PLC0415
    from ..t4_scene.sensors import driver_camera_model  # noqa: PLC0415

    return LiveT4Scene(
        config.t4_scene_history_rows,
        step_s=T4_SCENE_ROW_S,
        tick_s=config.simulation_timestep_s,
        rear_axle_offset_m=rear_axle_offset_m,
        wheel_base_m=config.t4_scene_wheel_base_m,
        cameras=[
            driver_camera_model(camera, rear_axle_offset_m)
            for camera in (config.cameras if config.t4_scene_cameras else ())
        ],
    )


def _driver_lanelet2_path(lanelet2_path: Optional[str]) -> Optional[str]:
    """The Lanelet2 map the driver's map set holds: ``driver.lanelet2_path``
    when given, else the run's own map (the file the ``MapManager`` read,
    ``map.pack``'s or ``map.lanelet2_path``'s), so the policy reads the map the
    scenario runs on -- its stop lines, crosswalks, junctions and barriers --
    in the ``local`` frame (:func:`_given_map_offset`).  ``None`` for a run
    with no Lanelet2 map of its own: the set's is then converted from the
    OpenDRIVE."""
    if lanelet2_path is not None:
        return lanelet2_path
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    try:
        own = Path(MapManager.get_instance().lanelet2_path)
    except RuntimeError:
        return None
    return str(own) if own.is_file() else None


def _given_map_offset(
    lanelet2_path: Optional[str],
) -> Optional[Tuple[float, float, float]]:
    """The offset to move the given Lanelet2 map (``driver.lanelet2_path``)
    into the ``local`` frame by, for :func:`export_map`'s ``local_offset``.

    Only the run's own map (the file the ``MapManager`` read, ``map.pack`` or
    ``map.lanelet2_path``) is known to be in the map frame -- the run's MGRS
    offset away from ``local``, which is how the ``MapManager`` reads it. Any
    other file is taken to be in the ``local`` frame already (as
    carla-ue5-maps' are) and copied as it is: ``None``.
    """
    if lanelet2_path is None:
        return None
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    manager = MapManager.get_instance()
    try:
        own = Path(manager.lanelet2_path)
        offset = (*manager.mgrs_offset, manager.z_offset)
    except RuntimeError:
        return None
    given = Path(lanelet2_path).expanduser()
    try:
        same = given.resolve() == own.resolve() or given.samefile(own)
    except OSError:
        same = False
    if not same:
        return None
    return (float(offset[0]), float(offset[1]), float(offset[2]))


def _own_map_points() -> Optional[Dict[int, Tuple[float, float, float]]]:
    """Where the run read each node of its own map, in the ``local`` frame, by
    node id: the ``MapManager``'s points less its offset (:func:`_given_map_offset`),
    for :func:`export_map`'s ``local_points``.

    The run's map is read through its projector, from lat/lon (or, for a
    ``Local`` map, from its local tags): the tags of a node need not be what
    it was read from -- a map with lat/lon alone, or MGRS tags under another
    projector (#4431) -- so the set's copy is written from these.  ``None``
    when no map is loaded.
    """
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    manager = MapManager.get_instance()
    try:
        ox, oy = manager.mgrs_offset
        oz = manager.z_offset
        layer = manager.lanelet_map.pointLayer
    except RuntimeError:
        return None
    return {
        int(point.id): (
            float(point.x) - ox,
            float(point.y) - oy,
            float(point.z) - oz,
        )
        for point in layer
    }
