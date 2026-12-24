"""Ego vehicle driven by ROS 2 nodes, over DDS, with the framework in the loop.

The framework stays the tick master and the one that applies control.  Every tick
the entity publishes the ego's state on ROS 2 topics, takes the commands that
arrived since the last tick, picks the source that drives (highest priority among
the fresh ones, :class:`~autoware_carla_scenario.ros2.commands.CommandArbiter`) and
applies its command:

* a planned trajectory is tracked by the framework's own
  :class:`~autoware_carla_scenario.driver.control.TrajectoryFollower`, as
  :class:`~autoware_carla_scenario.entity.carla_driver_entity.CarlaDriverEntity`
  tracks a policy's plan, on the speeds the trajectory carries;
* a steering/acceleration pair or an Autoware control command goes to CARLA's
  Ackermann controller, as VisionPilot's ``carla_control_publisher`` hands it over
  ``/carla/hero/ackermann_control_cmd``.

A command that is not all finite (a NaN or an infinity in a pose, a speed, an
acceleration, a steering angle or a jerk), a trajectory with a position beyond
:data:`~autoware_carla_scenario.driver.geometry.POSITION_LIMIT_M` (``1e8`` m,
far beyond any map), or one that would reach CARLA's
Ackermann controller out of float32's range (a ``steer_accel`` target speed
included), is refused before the arbiter sees it: it neither drives nor keeps
its source fresh.  The source's last good command drives on until the source
goes stale; with none, the source does not drive.

Nothing waits for a command: the loop runs at the pace
``ScenarioRunner`` sets (``max_tick_rate_hz``), and a source that falls silent
goes stale after its ``stale_s``.  That is how a ROS 2 bridge that relays to CARLA
behaves, and what a node measuring wall-clock deadlines -- a safety island's
heartbeat watch -- needs; a lockstep would stall the simulation under it.

Cameras and ``/clock`` are CARLA's to publish when it is built with ROS 2.  For a
server built without it, the entity publishes them itself: the cameras in
``cameras``, each frame from its sensor's callback, and ``/clock`` with the state.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import TYPE_CHECKING, Callable, List, Optional, Set, Tuple

from ..carla_release import server_is_mini_carla
from ..constants import FIXED_DELTA_SECONDS, US_PER_S
from ..debug_markers import DebugMarkers
from ..driver.base import EgoObservation
from ..driver.control import ControlConfig, TrajectoryFollower, VehicleCommand
from ..driver.control_output import server_ackermann_steer
from ..driver.geometry import Trajectory
from ..driver.observation import ego_observations, rear_axle_offset
from ..ego_base_link import clear_ego_base_link, set_ego_base_link
from ..ego_plan import PlanMarkers, ego_plan_markers
from ..ros2.commands import (
    Command,
    CommandArbiter,
    ControlCommand,
    EgoState,
    Selection,
    SteerAccelCommand,
    TrajectoryCommand,
    fits_float32,
)
from ..ros2.config import CommandSourceConfig, Ros2EgoConfig
from ..ros2.transport import CameraFrame, Ros2EgoTransport
from ..sensor.carla_camera import CarlaCameraSensor
from ..server import (
    BACKEND_CARLA,
    BACKEND_IN_PROCESS,
    BACKEND_MINI_CARLA,
    check_backend,
)
from ..utils.powertrain import ChaosPowertrain
from ..utils.turn_indicator import (
    autoware_report,
    show_autoware_command,
    turn_indicators_of,
)
from .externally_driven import ExternallyDrivenEgo, tire_steering_angle

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


logger = logging.getLogger(__name__)

__all__ = ["Ros2EgoEntity", "plan_from_trajectory"]

#: Below this speed (m/s) a trajectory without timing is not timed from it.
_MIN_TIMING_SPEED_MPS: float = 0.1


def plan_from_trajectory(
    command: TrajectoryCommand, anchor_us: int, truncate: bool = True
) -> Trajectory:
    """Return *command* as a timed plan in the local frame.

    Each point is stamped ``anchor_us + time_from_start``.  A trajectory whose
    ``time_from_start`` does not increase -- many planners leave it zero -- is
    timed from its speeds instead: each segment takes its length over the mean of
    its end speeds.

    Args:
        command: The received trajectory.
        anchor_us: The simulation time its first point belongs to.
        truncate: Timed from its speeds, end the plan where they fall below
            0.1 m/s, which it does not reach (for a follower that reads the
            plan in time).  ``False`` keeps every point, a stopped segment taking
            its length at 0.1 m/s and at least a microsecond, for a follower
            that reads the trajectory's own speeds -- which then keeps its stop.
    """
    points = command.points
    offsets = [point.time_from_start_us for point in points]
    if any(later <= earlier for earlier, later in zip(offsets, offsets[1:])):
        offsets = [0]
        for previous, point in zip(points, points[1:]):
            # math.hypot of the differences, which is math.dist's own
            # computation.
            start = previous.pose.position
            end = point.pose.position
            length = math.hypot(
                float(start[0]) - float(end[0]), float(start[1]) - float(end[1])
            )
            speed = 0.5 * (previous.velocity_mps + point.velocity_mps)
            if speed < _MIN_TIMING_SPEED_MPS:
                if truncate:
                    # The plan stops here: whatever follows is not reached.
                    break
                speed = _MIN_TIMING_SPEED_MPS
            offsets.append(offsets[-1] + max(int(round(length / speed * US_PER_S)), 1))
    plan = Trajectory.empty()
    for point, offset in zip(points, offsets):
        plan.append(anchor_us + offset, point.pose)
    return plan


class Ros2EgoEntity(ExternallyDrivenEgo):
    """Ego vehicle whose commands come from ROS 2 nodes over DDS.

    Args:
        config: Topics, domain and command sources.  ``None`` uses the defaults.
        control_config: Gains for tracking a trajectory.  ``None`` uses the
            defaults.
        transport: Pre-built transport, used by tests to substitute a fake.
            ``None`` builds a
            :class:`~autoware_carla_scenario.ros2.cyclone.CycloneRos2Transport`
            when the scenario starts, which needs the ``ros2`` extra.
        server_backend: The configured ``server.backend``, whose Ackermann
            steering convention applies until the connected server is
            identified (``server_is_mini_carla``), as for
            :class:`~.carla_driver_entity.CarlaDriverEntity`.
    """

    stack_name: str = "ROS 2"

    _config: Ros2EgoConfig
    #: Whether ``server.backend`` is mini-carla's, in a process or in this
    #: interpreter: its Ackermann steering is positive left.
    _configured_mini_carla: bool
    _transport: Optional[Ros2EgoTransport]
    _arbiter: CommandArbiter
    _follower: TrajectoryFollower
    _rear_axle_offset_m: float
    _open: bool
    _active: Optional[str]
    _active_fresh: bool
    _turn_command: Optional[int]
    _cameras: List[CarlaCameraSensor]
    #: Held while a frame is published, so that :meth:`on_scenario_end` cannot
    #: close the transport under a sensor thread.
    _publishing: threading.Lock
    #: The trajectory command last tracked, its timed plan and its markers.
    _planned: Optional[Tuple[TrajectoryCommand, Trajectory, PlanMarkers]]
    #: How many trajectory commands this session has tracked: the plans' steps.
    _plan_steps: int
    #: Whether the last tick tracked that plan, rather than another command.
    _tracking: bool
    #: The steer_accel command last applied and its Ackermann tuple, computed
    #: from the speed at the tick it was first applied: a held or repeated
    #: command keeps its target, as a relay node's does.
    _steer_accel: Optional[Tuple[SteerAccelCommand, Tuple[float, float, float, float]]]
    #: The sources a command has been refused from, each logged once.
    _refused_sources: Set[str]
    #: The sources braked for at apply time (out of float32's range), each
    #: logged once.
    _braked_sources: Set[str]

    def __init__(
        self,
        config: Optional[Ros2EgoConfig] = None,
        control_config: Optional[ControlConfig] = None,
        transport: Optional[Ros2EgoTransport] = None,
        *,
        server_backend: str = BACKEND_CARLA,
    ) -> None:
        super().__init__()
        check_backend(server_backend)
        self._configured_mini_carla = server_backend in (
            BACKEND_MINI_CARLA,
            BACKEND_IN_PROCESS,
        )
        self._config = config if config is not None else Ros2EgoConfig()
        self._transport = transport
        self._arbiter = CommandArbiter(self._config.sources)
        self._follower = TrajectoryFollower(control_config)
        self._rear_axle_offset_m = 0.0
        self._open = False
        self._active = None
        self._active_fresh = False
        #: The last ``TurnIndicatorsCommand`` value applied; ``None`` before any.
        self._turn_command: Optional[int] = None
        self._cameras = []
        self._publishing = threading.Lock()
        self._planned = None
        self._plan_steps = 0
        self._tracking = False
        self._steer_accel = None
        self._refused_sources = set()
        self._braked_sources = set()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> Ros2EgoConfig:
        """Return the settings."""
        return self._config

    @property
    def transport(self) -> Optional[Ros2EgoTransport]:
        """Return the transport, or ``None`` before the scenario starts."""
        return self._transport

    @property
    def active_source(self) -> Optional[str]:
        """The source that drove on the last tick, or ``None`` before any."""
        return self._active

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_scenario_start(self, world: "carla.World") -> None:
        """Join the DDS domain and publish the ego's first state.

        Raises:
            RuntimeError: If the ego actor has not been spawned yet.
            ImportError: If no transport was given and ``cyclonedds`` is not
                installed.
            Exception: Whatever the transport's ``open()`` raises, once the
                transport is closed; a later start opens it again.
        """
        actor = self.actor
        if actor is None:
            raise RuntimeError("Ros2EgoEntity.on_scenario_start called before spawn()")

        self._rear_axle_offset_m = rear_axle_offset(
            actor, self._config.rear_axle_offset_m
        )
        # The odometry is published at this offset: the run's records put the
        # ego's base_link there too.
        set_ego_base_link(self._rear_axle_offset_m)
        self._follower.powertrain = ChaosPowertrain.from_physics_control(
            actor.get_physics_control()
        )
        if self._transport is None:
            self._transport = _cyclone_transport(self._config)
        transport = self._transport
        try:
            transport.open()
        except Exception:
            # A transport that failed half-way may hold what it made so far:
            # closed here, as on_scenario_end closes only an open one, so a
            # retry of the scenario opens it afresh (#1870).
            try:
                transport.close()
            except Exception:  # noqa: BLE001 - the open's error is raised
                logger.exception("Failed to close the ROS 2 transport")
            raise
        self._open = True
        self._turn_command = None
        # A retried scenario runs this entity again: nothing the previous
        # attempt received or tracked drives this one.
        self._arbiter = CommandArbiter(self._config.sources)
        self._follower.reset()
        self._active = None
        self._active_fresh = False
        self._planned = None
        self._plan_steps = 0
        self._tracking = False
        self._steer_accel = None
        self._refused_sources = set()
        self._braked_sources = set()
        self._transport.publish_state(self._state(world, actor)[0])
        # The actor, not narrowed by the check above for the camera's attach().
        mount: "carla.Actor" = actor
        for index, camera in enumerate(self._config.cameras):
            sensor = CarlaCameraSensor(
                camera.to_sensor_config(), self._frame_publisher(index)
            )
            sensor.attach(world, mount)
            self._cameras.append(sensor)
            logger.info("Publishing camera %r on %s", camera.logical_id, camera.topic)

    def on_tick(self, world: "carla.World", elapsed: float) -> None:
        """Publish the ego's state, take the commands, and apply the one that drives."""
        actor = self.actor
        transport = self._transport
        if actor is None or transport is None or not self._open:
            return
        # Before the state: the report it carries is then this tick's command.
        self._show_turn_indicators(actor, transport.poll_turn_indicators())
        state, observation = self._state(world, actor)
        transport.publish_state(state)
        for source_name, command in transport.poll():
            # A non-finite command, a trajectory with a position beyond
            # POSITION_LIMIT_M, or a command out of float32's range where it
            # reaches CARLA, is refused here, before it could be selected or
            # keep its source fresh: a source sending nothing else goes stale.
            if not self._arbiter.observe(source_name, command, state.stamp_us):
                self._refuse_non_finite(source_name, command)
        selection = self._arbiter.select(state.stamp_us)
        self._note_selection(selection)
        self._apply(actor, selection, observation)

    def _show_turn_indicators(
        self, actor: "carla.Actor", command: Optional[int]
    ) -> None:
        """Light the ego's indicators when Autoware's ``TurnIndicatorsCommand`` changes.

        Autoware publishes it every cycle; applied only on a change, it leaves the
        indicators a scenario set (``TurnIndicatorAction``) until Autoware asks
        for others, and costs no light-state read the rest of the time.
        """
        if command is None or command == self._turn_command:
            return
        value: int = command
        self._turn_command = value
        try:
            changed = show_autoware_command(actor, value)
        except ValueError:
            logger.warning(
                "TurnIndicatorsCommand %d is none of the message's values; ignored",
                value,
            )
            return
        if changed:
            logger.info("Turn indicators: command %d", value)

    def on_scenario_end(self, world: "carla.World") -> None:
        """Leave the DDS domain.

        The cameras are destroyed first.  A failure is logged rather than raised,
        so it cannot abort the rest of the scenario's cleanup.
        """
        clear_ego_base_link()
        for sensor in self._cameras:
            try:
                sensor.destroy()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.exception("Failed to destroy a published camera")
        self._cameras = []
        with self._publishing:
            self._close_transport()

    def _close_transport(self) -> None:
        if self._transport is not None and self._open:
            try:
                self._transport.close()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.exception("Failed to close the ROS 2 transport")
        self._open = False

    def _frame_publisher(self, index: int) -> Callable[["carla.Image"], None]:
        """The listener of camera *index*: it hands each frame to :meth:`_publish_frame`."""

        def publish(image: "carla.Image") -> None:
            self._publish_frame(index, image)

        return publish

    def _publish_frame(self, index: int, image: "carla.Image") -> None:
        """A published camera's listener: hand its frame to the transport.

        Runs on a CARLA sensor thread.  A frame after :meth:`on_scenario_end`
        has closed the transport is dropped.
        """
        with self._publishing:
            transport = self._transport
            if transport is None or not self._open:
                return
            bgra = bytes(image.raw_data)
            try:
                transport.publish_image(
                    CameraFrame(
                        camera=index,
                        stamp_us=int(round(float(image.timestamp) * US_PER_S)),
                        width=int(image.width),
                        height=int(image.height),
                        bgra=bgra,
                    )
                )
            except Exception:  # noqa: BLE001 - a sensor thread must not die
                logger.exception("Failed to publish a camera frame")

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def _state(
        self, world: "carla.World", actor: "carla.Actor"
    ) -> tuple[EgoState, EgoObservation]:
        stamp_us = int(
            round(float(world.get_snapshot().timestamp.elapsed_seconds) * US_PER_S)
        )
        # The follower tracks plans on the ground, by the yaw-only rig the driver
        # contract has; the odometry is base_link's, roll and pitch included
        # (#2829), as Autoware reads a slope off its pitch.
        observation, base_link = ego_observations(
            actor, stamp_us, self._rear_axle_offset_m
        )
        state = EgoState(
            stamp_us=stamp_us,
            pose=base_link.pose,
            linear_velocity=base_link.linear_velocity,
            angular_velocity=base_link.angular_velocity,
            speed_mps=base_link.speed_mps,
            # Two server round trips a tick: only when something reads it.
            steering_tire_angle_rad=(
                tire_steering_angle(actor)
                if self._config.steering_status_topic
                else 0.0
            ),
            # One more, likewise.
            turn_indicators=(
                autoware_report(turn_indicators_of(actor))
                if self._config.turn_indicators_report_topic
                else 1
            ),
        )
        return state, observation

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def _note_selection(self, selection: Optional[Selection]) -> None:
        name: Optional[str] = None
        if selection is not None:
            name = selection.source.name
        fresh = selection is not None and selection.fresh
        if name != self._active:
            logger.info("Ego driven by command source %r", name)
            self._follower.reset()
            self._planned = None
            self._steer_accel = None
        elif self._active_fresh and not fresh:
            logger.warning(
                "Command source %r went stale; %s",
                name,
                "holding its last command"
                if self._config.on_stale == "hold"
                else "braking",
            )
        elif fresh and not self._active_fresh:
            logger.info("Command source %r is fresh again", name)
            if self._config.on_stale == "brake":
                # The ego was braked while the source was stale, not driven by
                # the follower: its integrators and state would resume from a
                # gap they did not see.  Held, the follower tracked on, so it
                # carries on.
                self._follower.reset()
        self._active = name
        self._active_fresh = fresh

    def _apply(
        self,
        actor: "carla.Actor",
        selection: Optional[Selection],
        observation: EgoObservation,
    ) -> None:
        self._tracking = False
        if selection is None or (
            not selection.fresh and self._config.on_stale == "brake"
        ):
            self._send_control(actor, VehicleCommand(brake=1.0).to_carla_control())
            return
        command = selection.command
        source = selection.source
        if isinstance(command, TrajectoryCommand):
            trajectory: TrajectoryCommand = command
            self._follower.follow_wheel_grip(actor)
            self._follower.follow_steering(actor)
            self._follower.follow_pitch(actor)
            vehicle_command = self._follower.step(
                self._plan(trajectory, selection.received_us),
                observation.pose,
                observation.speed_mps,
                FIXED_DELTA_SECONDS,
                yaw_rate_rps=float(observation.angular_velocity[2]),
                now_us=observation.timestamp_us,
                gear=int(actor.get_control().gear),
                # The trajectory's own speeds and accelerations, as Autoware's
                # controller reads them.
                plan_velocities_mps=[
                    float(point.velocity_mps) for point in trajectory.points
                ],
                plan_accelerations_mps2=[
                    float(point.acceleration_mps2) for point in trajectory.points
                ],
            )
            self._send_control(actor, vehicle_command.to_carla_control())
            self._tracking = True
            return
        if isinstance(command, SteerAccelCommand):
            steer_accel: SteerAccelCommand = command
            right_rad, speed_mps, acceleration_mps2, jerk_mps3 = (
                self._steer_accel_target(steer_accel, source, observation.speed_mps)
            )
            # ``steering_sign * steering`` is positive to the right, as UE
            # CARLA's Ackermann steer: the server's convention from positive
            # left.
            steer_rad = server_ackermann_steer(
                -right_rad, positive_left=self._positive_left_steer()
            )
        else:
            control: ControlCommand = command
            # Autoware steers positive to the left: the server's convention
            # (UE CARLA's Ackermann steer is positive to the right).
            steer_rad = server_ackermann_steer(
                control.steering_tire_angle_rad,
                positive_left=self._positive_left_steer(),
            )
            speed_mps = control.velocity_mps
            acceleration_mps2 = control.acceleration_mps2
            # Handed over as given, its sign included: CARLA's Ackermann
            # controller does not use the jerk (it stores the magnitude and
            # never reads it), so it has no effect on the vehicle.
            jerk_mps3 = source.jerk_mps3
            control_jerk = control.jerk_mps3
            if control_jerk is not None:
                jerk_mps3 = control_jerk
        # Defence in depth: the arbiter took only commands whose numbers, and
        # whose steer_accel step ``acceleration * speed_horizon_s``, fit a
        # float32 (command_is_applicable), so this does not fire for a speed a
        # vehicle reaches.  Were the target out of float32's range all the
        # same, typesafe_carla would refuse the control with a CarlaError (an
        # infinity once rounded to float32), ending the run: the ego brakes
        # instead.
        if not (
            fits_float32(steer_rad)
            and fits_float32(speed_mps)
            and fits_float32(acceleration_mps2)
            and fits_float32(jerk_mps3)
        ):
            self._brake_out_of_range(source.name)
            self._send_control(actor, VehicleCommand(brake=1.0).to_carla_control())
            return
        import typesafe_carla.carla as _carla  # noqa: PLC0415

        self._send_ackermann_control(
            actor,
            _carla.VehicleAckermannControl(
                steer=float(steer_rad),
                steer_speed=0.0,
                # Signed: CARLA's Ackermann controller reverses for a negative
                # target speed, as Autoware's velocity is negative when it
                # reverses (it comes to a stop before changing direction).
                speed=float(speed_mps),
                acceleration=float(acceleration_mps2),
                jerk=float(jerk_mps3),
            ),
        )

    def _positive_left_steer(self) -> bool:
        """Whether the server's Ackermann steer is positive left: mini-carla's,
        the configured backend's until the server is identified."""
        return server_is_mini_carla(default=self._configured_mini_carla)

    def _steer_accel_target(
        self,
        command: SteerAccelCommand,
        source: CommandSourceConfig,
        speed_mps: float,
    ) -> Tuple[float, float, float, float]:
        """The Ackermann tuple of *command*, its steering positive right,
        computed once while it is the one applied.

        VisionPilot's ``carla_control_publisher`` turns each message into the
        target speed ``speed + acceleration * speed_horizon_s`` once, and CARLA
        holds it: the entity does the same, from the speed at the tick the
        command is first applied, so that re-applying it (on a later tick, or
        holding it once its source is stale) does not climb by
        ``acceleration * speed_horizon_s`` a tick.  The cache is keyed on the
        command object, so a new command with the same values recomputes.
        """
        cached = self._steer_accel
        if cached is None or cached[0] is not command:
            # Never below zero: a deceleration past standstill is a stop, not
            # the reverse a negative target speed asks CARLA for.
            target = (
                source.steering_sign * command.steering_rad,
                max(
                    0.0,
                    speed_mps + command.acceleration_mps2 * source.speed_horizon_s,
                ),
                command.acceleration_mps2,
                source.jerk_mps3,
            )
            self._steer_accel = (command, target)
            return target
        return cached[1]

    def _refuse_non_finite(self, source_name: str, command: Command) -> None:
        """Log, once a session per source, that *command* was refused: not all
        finite, or a trajectory with a position beyond any map, or a ``control``
        or ``steer_accel`` command out of float32's range where it reaches CARLA.

        A source can send one every cycle: logged each time, it would flood the
        log at its rate.  The refusals that follow are silent; the source going
        stale, if it sends nothing else, is logged by :meth:`_note_selection`.
        """
        if source_name in self._refused_sources:
            return
        self._refused_sources.add(source_name)
        why = (
            "a position beyond any map"
            if isinstance(command, TrajectoryCommand)
            else "out of float32's range where it reaches CARLA"
        )
        logger.warning(
            "Command source %r sent a non-finite command (NaN, infinite, or "
            "%s): refused, and it "
            "does not keep the source fresh; its last good command drives on "
            "until the source goes stale (logged once per source)",
            source_name,
            why,
        )

    def _brake_out_of_range(self, source_name: str) -> None:
        """Log, once a session per source, that the selected command's
        Ackermann target was out of float32's range, and the ego braked."""
        if source_name in self._braked_sources:
            return
        self._braked_sources.add(source_name)
        logger.warning(
            "Command source %r drives with an Ackermann target out of "
            "float32's range, which CARLA would take as infinite: the ego "
            "brakes on each tick this command drives (logged once per source)",
            source_name,
        )

    def debug_markers(self) -> DebugMarkers:
        """The trajectory being tracked, as a line along the road; none while
        another kind of command drives."""
        planned = self._planned
        if self._tracking and planned is not None:
            return planned[2]
        return DebugMarkers()

    def _plan(self, command: TrajectoryCommand, received_us: int) -> Trajectory:
        """The timed plan of *command*, built once while it is the one tracked."""
        if self._planned is None or self._planned[0] is not command:
            anchor_us = command.stamp_us if command.stamp_us > 0 else received_us
            plan = plan_from_trajectory(
                command,
                anchor_us,
                truncate=self._follower.config.longitudinal_controller
                == "time_indexed",
            )
            self._plan_steps += 1
            self._planned = (
                command,
                plan,
                ego_plan_markers(plan, anchor_us, self._plan_steps),
            )
        return self._planned[1]


def _cyclone_transport(config: Ros2EgoConfig) -> Ros2EgoTransport:
    try:
        from ..ros2.cyclone import CycloneRos2Transport  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "ego.entity=ros2 needs Cyclone DDS's Python binding: install the "
            "'ros2' extra (pip install 'autoware-carla-scenario[ros2]'). "
            f"({exc})"
        ) from exc
    return CycloneRos2Transport(config)
