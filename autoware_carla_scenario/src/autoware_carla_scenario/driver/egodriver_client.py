"""gRPC client for the alpasim ``egodriver.EgodriverService`` contract.

This is the *runtime* half of the conversation: the scenario framework renders
observations from CARLA and asks a driver policy -- running as a separate gRPC server,
for example ``carla-driver-interface serve``, or served by the run itself
(``driver.policy``) -- what to do next. ``driver.transport`` says how it is reached:
over TCP, over a Unix domain socket, or (a policy the run serves) by calling its
servicer directly, with the same messages and bytes as on the wire.

The generated stubs come from the alpasim protos vendored in ``carla-driver-interface``,
so the messages are wire compatible with an upstream alpasim driver as well; see
``carla_driver_interface/proto/README.md``.
"""

from __future__ import annotations

import atexit
import logging
import math
import os
import shutil
import tempfile
import threading
from typing import Any, Mapping, Optional, Sequence, cast

import numpy as np
import yaml

from ..platform_dependency import missing_dependency

try:
    import grpc
except ImportError as _exc:
    raise missing_dependency(
        "grpcio", "the egodriver client (`ego=carla_driver`)", "grpc"
    ) from _exc

from carla_driver_interface.contract import (
    CONTRACT_REVISION,
    cameras_to_revision,
    contract_metadata,
    negotiate,
)
from carla_driver_interface.driver import BaseDriver
from carla_driver_interface.geometry import body_to_optical
from carla_driver_interface.policies import load_policy
from carla_driver_interface.protocol import (
    EGODRIVER_SERVICE_FULL_NAME,
    MAX_MESSAGE_BYTES,
    add_CarlaVehicleServiceServicer_to_server,
    add_EgodriverServiceServicer_to_server,
    carla_driver_pb2,
    carla_driver_pb2_grpc,
    channel_options,
    common_pb2,
    egodriver_pb2,
    egodriver_pb2_grpc,
    sensorsim_pb2,
    unpack_debug_info,
    warn_newer_fields,
)
from carla_driver_interface.server import build_server
from carla_driver_interface.service import EgodriverServicer
from numpy.typing import NDArray

from ..seed import resolve_seed
from .base import (
    BaseEgoDriverClient,
    DriveOutcome,
    DriverCameraLens,
    DriverClientConfig,
    EgoObservation,
)
from .control_output import decode_control_output
from .geometry import Pose, Trajectory, waypoints_to_proto
from .observation import EgoBox, sensor_pose_in_rig

logger = logging.getLogger(__name__)

#: A plan with a non-finite orientation is logged the first time, then once in
#: this many (as the trajectory follower logs the non-finite plans it refuses).
_NON_FINITE_LOG_EVERY = 100

# The wire constants live with the contract; re-exported for existing callers.
__all__ = [
    "EGODRIVER_SERVICE_FULL_NAME",
    "MAX_MESSAGE_BYTES",
    "EgoDriverGrpcClient",
    "channel_options",
]


class EgoDriverGrpcClient(BaseEgoDriverClient):
    """Talks to a driver policy over ``egodriver.EgodriverService``.

    Args:
        config: Connection and cadence settings.
        channel: Pre-built channel to use instead of dialling
            :attr:`DriverClientConfig.address`.  Intended for tests, which run the
            policy in-process.
    """

    def __init__(
        self,
        config: DriverClientConfig,
        channel: Optional[grpc.Channel] = None,
    ) -> None:
        super().__init__(config)
        self._owns_channel = channel is None
        self._channel: Optional[grpc.Channel] = channel
        self._stub: Optional[egodriver_pb2_grpc.EgodriverServiceStub] = None
        self._vehicle: Optional[carla_driver_pb2_grpc.CarlaVehicleServiceStub] = None
        #: Whether the policy serves ``CarlaVehicleService``; ``False`` once it
        #: answered UNIMPLEMENTED (carla-driver-interface < 2.1), so it is not
        #: asked again.
        self._serves_vehicle_commands = True
        self._session_uuid: Optional[str] = None
        #: How many plans with a non-finite orientation arrived (the log's rate limit).
        self._non_finite_plans = 0
        #: Where the policy is, for the log: an address, or the in-process servicer.
        self._target = "an injected channel" if channel is not None else config.address
        #: Whether this client's session claimed the policy this run serves
        #: (:func:`_claim`), from the first thing lent it until close_session.
        self._claimed = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    @property
    def session_uuid(self) -> Optional[str]:
        """Return the active session id, or ``None`` before :meth:`start_session`."""
        return self._session_uuid

    def _claim_policy(self) -> None:
        """Claim the policy this run serves (``driver.policy``) for this
        client's session, once until :meth:`close_session`: the policies no
        open session uses are stopped (:func:`_claim`)."""
        if self._config.policy is None or self._claimed:
            return
        _claim(self._config.policy, self._config.policy_settings)
        self._claimed = True

    def _connect(self) -> egodriver_pb2_grpc.EgodriverServiceStub:
        """Return the stub, opening the configured transport on first use."""
        if self._stub is not None:
            return self._stub
        if self._channel is None:
            self._channel, self._target = _open_channel(self._config)
        self._stub = egodriver_pb2_grpc.EgodriverServiceStub(self._channel)
        self._vehicle = carla_driver_pb2_grpc.CarlaVehicleServiceStub(self._channel)
        return self._stub

    def _camera_specs(self, rear_axle_offset_m: float = 0.0) -> list:
        """Return the ``AvailableCamera`` entries describing the configured rig.

        As contract revision 2 declares them: ``rig_to_camera`` is the camera's
        optical frame in the rig (x right, y down, z along the optical axis).

        Args:
            rear_axle_offset_m: Where the rig origin (the rear axle) is from the
                actor origin the cameras are mounted relative to; the mount is
                moved by it, as the LiDAR's and the T4 calibration's are.
        """
        cameras = []
        for camera in self._config.cameras:
            spec = sensorsim_pb2.CameraSpec(
                logical_id=camera.logical_id,
                resolution_h=camera.image_height,
                resolution_w=camera.image_width,
            )
            if camera.lens is None:
                sensor = camera.to_sensor_config()
                spec.opencv_pinhole_param.CopyFrom(
                    sensorsim_pb2.OpenCVPinholeCameraParam(
                        principal_point_x=sensor.cx,
                        principal_point_y=sensor.cy,
                        focal_length_x=sensor.fx,
                        focal_length_y=sensor.fy,
                    )
                )
            else:
                spec.ftheta_param.CopyFrom(_ftheta_param(camera.lens))
            cameras.append(
                sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
                    intrinsics=spec,
                    # Without this the policy sees the protobuf-default (identity,
                    # origin) pose and reads every frame from the wrong viewpoint,
                    # not even the configured (1.5, 0, 1.6) mount.  The mount is
                    # relative to the actor origin, where CARLA attaches the
                    # camera, so it moves to the rig origin (the rear axle).
                    rig_to_camera=body_to_optical(
                        sensor_pose_in_rig(
                            camera.position_x,
                            camera.position_y,
                            camera.position_z,
                            camera.roll,
                            camera.pitch,
                            camera.yaw,
                            rear_axle_offset_m,
                        )
                    ).to_proto(),
                    logical_id=camera.logical_id,
                )
            )
        return cameras

    # ------------------------------------------------------------------
    # BaseEgoDriverClient interface
    # ------------------------------------------------------------------

    def start_session(
        self,
        session_uuid: str,
        scene_id: str,
        *,
        rear_axle_offset_m: float = 0.0,
        box: Optional[EgoBox] = None,
        steering: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Open a rollout session with the policy.

        Also calls ``get_version`` first so that an unreachable or mismatched policy
        fails immediately with a clear message rather than midway through the scenario.
        Its answer says which contract revision the policy speaks
        (``carla_driver_interface.contract``); the cameras are declared in that
        revision, so a policy on carla-driver-interface 1.x still reads them right.

        Args:
            session_uuid: Identifier correlating every subsequent call.
            scene_id: Human-readable scene name for the policy's debug output.
            rear_axle_offset_m: Where the rig origin (the rear axle) is from the
                actor origin, along the actor's x axis (negative behind); the
                cameras' ``rig_to_camera`` is moved by it.
            box: The ego's bounding box, declared as the vehicle's
                ``bounding_box`` and ``rig_to_bounding_box``; ``None`` declares
                none.
            steering: The ego's steering, lent to the policy before the
                session opens (:func:`_lend_steering`); ``None`` lends none.

        Raises:
            grpc.RpcError: If the policy cannot be reached.
            carla_driver_interface.contract.ContractError: If the policy speaks a
                revision this release cannot translate.
        """
        try:
            self._claim_policy()
            stub = self._connect()
            _lend_steering(self._config, session_uuid, steering)
            self._open_session(stub, session_uuid, scene_id, rear_axle_offset_m, box)
        except BaseException:
            # Do not leave what _connect opened behind: nothing will call
            # close_session for a session that never opened.  A failure while
            # closing must not mask the one that got us here.
            try:
                self.close_session()
            except Exception:
                logger.warning(
                    "closing after a failed start_session failed", exc_info=True
                )
            raise

    def lend_vehicle_type(self, session_uuid: str, vehicle_type: str) -> None:
        """Lend the policy session *session_uuid*'s ego CARLA blueprint
        (:func:`_lend_vehicle_type`), before :meth:`start_session` opens it."""
        self._claim_policy()
        _lend_vehicle_type(self._config, session_uuid, vehicle_type)

    def lend_session_timing(
        self, session_uuid: str, replan_period_s: float, tick_s: float
    ) -> None:
        """Lend the policy session *session_uuid*'s timing
        (:func:`_lend_session_timing`), before :meth:`start_session` opens it."""
        self._claim_policy()
        _lend_session_timing(self._config, session_uuid, replan_period_s, tick_s)

    def lend_actor_range(self, session_uuid: str, range_m: float) -> None:
        """Lend the policy session *session_uuid*'s actor range
        (:func:`_lend_actor_range`), before :meth:`start_session` opens it."""
        self._claim_policy()
        _lend_actor_range(self._config, session_uuid, range_m)

    def _open_session(
        self,
        stub: egodriver_pb2_grpc.EgodriverServiceStub,
        session_uuid: str,
        scene_id: str,
        rear_axle_offset_m: float,
        box: Optional[EgoBox] = None,
    ) -> None:
        """Negotiate the contract revision and open the session on *stub*."""
        version, revision = negotiate(stub, timeout=self._config.timeout_s)
        logger.info(
            "Connected to %s at %s (version_id=%r git_hash=%r contract revision %d)",
            EGODRIVER_SERVICE_FULL_NAME,
            self._target,
            version.version_id,
            version.git_hash,
            revision,
        )

        request = egodriver_pb2.DriveSessionRequest(
            session_uuid=session_uuid,
            random_seed=resolve_seed(self._config.random_seed),
            debug_info=egodriver_pb2.DriveSessionRequest.DebugInfo(scene_id=scene_id),
            rollout_spec=egodriver_pb2.DriveSessionRequest.RolloutSpec(
                vehicle=egodriver_pb2.DriveSessionRequest.RolloutSpec.VehicleDefinition(
                    available_cameras=cameras_to_revision(
                        self._camera_specs(rear_axle_offset_m),
                        CONTRACT_REVISION,
                        revision,
                    )
                )
            ),
        )
        if box is not None:
            vehicle = request.rollout_spec.vehicle
            size_x, size_y, size_z = box.size_m
            vehicle.bounding_box.CopyFrom(
                common_pb2.AABB(size_x=size_x, size_y=size_y, size_z=size_z)
            )
            vehicle.rig_to_bounding_box.CopyFrom(box.rig_to_box.to_proto())
        # Recorded before the call: a call that fails on this side (its
        # deadline passing while the policy's on_session_start runs, say) may
        # still have opened the session on the server, and start_session's
        # failure path closes only a session it knows of (#2575).
        self._session_uuid = session_uuid
        try:
            stub.start_session(
                request,
                timeout=self._config.timeout_s,
                metadata=contract_metadata(revision),
            )
        except grpc.RpcError as error:
            if cast(grpc.Call, error).code() == grpc.StatusCode.ALREADY_EXISTS:
                # The uuid is another session's: closing it would end that one.
                self._session_uuid = None
            raise
        logger.info("Driver session started: uuid=%s scene=%s", session_uuid, scene_id)

    def submit_route(
        self, timestamp_us: int, waypoints_in_rig: NDArray[np.float64]
    ) -> None:
        """Send the route the ego should follow, in the rig frame."""
        stub = self._require_session()
        route = egodriver_pb2.Route(
            timestamp_us=timestamp_us,
            waypoints=waypoints_to_proto(np.asarray(waypoints_in_rig).reshape(-1, 3)),
        )
        stub.submit_route(
            egodriver_pb2.RouteRequest(session_uuid=self._session_uuid, route=route),
            timeout=self._config.timeout_s,
        )

    def submit_image_observation(
        self,
        logical_id: str,
        frame_start_us: int,
        frame_end_us: int,
        image_bytes: bytes,
    ) -> None:
        """Send one encoded camera frame."""
        stub = self._require_session()
        stub.submit_image_observation(
            egodriver_pb2.RolloutCameraImage(
                session_uuid=self._session_uuid,
                camera_image=egodriver_pb2.RolloutCameraImage.CameraImage(
                    frame_start_us=frame_start_us,
                    frame_end_us=frame_end_us,
                    image_bytes=image_bytes,
                    logical_id=logical_id,
                ),
            ),
            timeout=self._config.timeout_s,
        )

    def submit_egomotion_observation(
        self, observations: Sequence[EgoObservation]
    ) -> None:
        """Send the ego's estimated poses and dynamic states since the last step."""
        if not observations:
            return
        stub = self._require_session()
        trajectory = Trajectory(
            [observation.timestamp_us for observation in observations],
            [observation.pose for observation in observations],
        ).to_proto()
        states = [
            common_pb2.DynamicState(
                linear_velocity=_vec3(observation.linear_velocity),
                angular_velocity=_vec3(observation.angular_velocity),
                linear_acceleration=_vec3(observation.linear_acceleration),
            )
            for observation in observations
        ]
        stub.submit_egomotion_observation(
            egodriver_pb2.RolloutEgoTrajectory(
                session_uuid=self._session_uuid,
                trajectory=trajectory,
                dynamic_states=states,
            ),
            timeout=self._config.timeout_s,
        )

    def submit_recording_ground_truth(
        self, timestamp_us: int, trajectory_in_rig: Trajectory
    ) -> None:
        """Send the reference trajectory, in the rig frame."""
        stub = self._require_session()
        stub.submit_recording_ground_truth(
            egodriver_pb2.GroundTruthRequest(
                session_uuid=self._session_uuid,
                ground_truth=egodriver_pb2.GroundTruth(
                    timestamp_us=timestamp_us,
                    trajectory=trajectory_in_rig.to_proto(),
                ),
            ),
            timeout=self._config.timeout_s,
        )

    def drive(
        self,
        time_now_us: int,
        time_query_us: int,
        renderer_data: bytes = b"",
    ) -> DriveOutcome:
        """Ask the policy for a plan.

        Returns:
            The plan in the **local** frame, plus the policy's termination flag,
            its vehicle command (``CarlaVehicleService.get_vehicle_command``,
            asked right after) and whatever diagnostics it chose to surface.
        """
        stub = self._require_session()
        request = egodriver_pb2.DriveRequest(
            session_uuid=self._session_uuid,
            time_now_us=time_now_us,
            time_query_us=time_query_us,
            renderer_data=renderer_data,
        )
        if self._config.uses_carla_protocol:
            return self._drive_carla(request)

        response = stub.drive(request, timeout=self._config.timeout_s)
        warn_newer_fields(response, "the policy")
        raw_debug = bytes(response.debug_info.unstructured_debug_info)
        outcome = DriveOutcome(
            trajectory=self._plan_from_proto(response.trajectory),
            terminate_session=bool(response.terminate_session),
            debug_info=raw_debug,
        )
        _decode_debug_info(raw_debug, outcome)
        command = self._vehicle_command()
        if command is not None:
            outcome.turn_indicator = int(command.turn_indicator)
        return outcome

    def _drive_carla(self, request: egodriver_pb2.DriveRequest) -> DriveOutcome:
        vehicle = self._vehicle
        assert vehicle is not None  # noqa: S101 - established by the open session
        response = vehicle.drive_carla(request, timeout=self._config.timeout_s)
        warn_newer_fields(response, "the policy")
        outcome = DriveOutcome(
            trajectory=Trajectory.empty(),
            planning_output=response.planning_output,
            control_output=(
                decode_control_output(response.control_output)
                if response.control_output and self._config.output_mode == "control"
                else None
            ),
            terminate_session=response.terminate_session,
            turn_indicator=int(response.turn_indicator),
            debug_info=response.debug_info.SerializeToString(),
        )
        _set_debug_info(outcome, response.debug_info)
        return outcome

    def _plan_from_proto(self, message: common_pb2.Trajectory) -> Trajectory:
        """The policy's plan, with each pose whose orientation is not finite made
        a NaN position.

        ``Trajectory.from_proto`` cannot carry a NaN quaternion (scipy refuses it,
        and the run would end); a NaN position it carries, and the trajectory
        follower and Autoware's lateral chain refuse the plan for it, keeping the
        last one, as for a policy's NaN position.  Logged the first time, then once
        in a hundred.
        """
        bad = [
            index
            for index, entry in enumerate(message.poses)
            if not _all_finite(
                entry.pose.quat.x,
                entry.pose.quat.y,
                entry.pose.quat.z,
                entry.pose.quat.w,
            )
        ]
        if not bad:
            return Trajectory.from_proto(message)
        if self._non_finite_plans % _NON_FINITE_LOG_EVERY == 0:
            logger.warning(
                "The policy's plan has a non-finite orientation at %d of its %d "
                "poses (NaN or infinite); it is refused and the last plan tracked "
                "on (%d such plans so far)",
                len(bad),
                len(message.poses),
                self._non_finite_plans + 1,
            )
        self._non_finite_plans += 1
        refused = set(bad)
        timestamps = [int(entry.timestamp_us) for entry in message.poses]
        poses = [
            Pose(np.full(3, np.nan), np.array([0.0, 0.0, 0.0, 1.0]))
            if index in refused
            else Pose.from_proto(entry.pose)
            for index, entry in enumerate(message.poses)
        ]
        return Trajectory(timestamps, poses)

    def _vehicle_command(self) -> Optional[carla_driver_pb2.VehicleCommand]:
        """Read indicators from the existing side channel for legacy policies."""
        if not self._serves_vehicle_commands or self._vehicle is None:
            return None
        try:
            return self._vehicle.get_vehicle_command(
                carla_driver_pb2.VehicleCommandRequest(session_uuid=self._session_uuid),
                timeout=self._config.timeout_s,
            )
        except grpc.RpcError as error:
            if cast(grpc.Call, error).code() != grpc.StatusCode.UNIMPLEMENTED:
                # The plan already arrived: an indicator is not worth losing it.
                logger.warning(
                    "get_vehicle_command failed (%s); no turn indicator this step",
                    cast(grpc.Call, error).code(),
                )
                return None
            logger.info(
                "The driver policy serves no CarlaVehicleService "
                "(carla-driver-interface < 2.1); it commands no turn indicators"
            )
            self._serves_vehicle_commands = False
            return None

    def close_session(self) -> None:
        """Close the session, and the channel if this client opened it.

        An injected channel is kept (its owner closes it), so the next
        ``start_session`` rebuilds the stubs on it.  The policy this run serves
        is no longer claimed (:func:`_claim`): it is kept for the next case, and
        stopped once a session opens on another.  Safe to call more than once.
        """
        if self._stub is not None and self._session_uuid is not None:
            try:
                self._stub.close_session(
                    egodriver_pb2.DriveSessionCloseRequest(
                        session_uuid=self._session_uuid
                    ),
                    timeout=self._config.timeout_s,
                )
            except grpc.RpcError:
                logger.warning("close_session RPC failed", exc_info=True)
        self._session_uuid = None
        self._stub = None
        self._vehicle = None
        self._serves_vehicle_commands = True
        if self._channel is not None and self._owns_channel:
            self._channel.close()
            self._channel = None
        if self._claimed and self._config.policy is not None:
            self._claimed = False
            _release(self._config.policy, self._config.policy_settings)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _require_session(self) -> egodriver_pb2_grpc.EgodriverServiceStub:
        """Return the stub, asserting a session is open.

        Raises:
            RuntimeError: If :meth:`start_session` has not been called.
        """
        if self._stub is None or self._session_uuid is None:
            raise RuntimeError("No driver session is open. Call start_session() first.")
        return self._stub


def _decode_debug_info(raw: bytes, outcome: DriveOutcome) -> None:
    """Fill *outcome*'s diagnostics from a ``CarlaDriveDebugInfo`` payload.

    The field is deliberately unstructured in the alpasim contract, so anything
    that fails to parse is left alone rather than treated as an error -- a policy
    is free to put its own encoding there.
    """
    message = unpack_debug_info(raw)
    if message is not None:
        _set_debug_info(outcome, message)


def _set_debug_info(
    outcome: DriveOutcome, message: carla_driver_pb2.CarlaDriveDebugInfo
) -> None:
    outcome.policy_name = str(message.policy_name)
    outcome.inference_seconds = float(message.inference_seconds)
    outcome.debug_scalars = dict(message.scalars)


def _all_finite(*values: float) -> bool:
    """Whether every one of *values* is finite."""
    return all(math.isfinite(value) for value in values)


def _vec3(values: NDArray[np.float64]) -> common_pb2.Vec3:
    """Return *values* as a protobuf ``Vec3``."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return common_pb2.Vec3(x=array[0], y=array[1], z=array[2])


def _open_channel(config: DriverClientConfig) -> tuple[grpc.Channel, str]:
    """A channel to the configured policy over ``config.transport``, and where it is."""
    if config.policy is None:
        # A policy in a process of its own, at a TCP or a unix: address.
        return (
            grpc.insecure_channel(config.address, options=channel_options()),
            config.address,
        )
    spec, settings = config.policy, config.policy_settings
    _lend_map_dir(_policy(spec, settings), config.map_directory)
    if config.transport == "direct":
        return _in_process_channel(spec, settings), f"policy {spec!r} (direct)"
    if config.transport == "unix":
        target = _serve_on_unix_socket(spec, settings)
    else:
        target = f"localhost:{_serve_in_process(spec, settings)}"
    return grpc.insecure_channel(target, options=channel_options()), target


def _policy(spec: str, settings: Optional[str] = None) -> BaseDriver:
    """The *spec* policy, one whatever transport reaches it (:class:`_Served`).

    Every scenario's session on it goes to the same policy, which the protocol
    resets between sessions, so consecutive cases on it load a model once, not
    per scenario; it is dropped once a case opens its sessions on other
    policies only (:func:`_claim`). *settings*, a YAML file of the policy's
    keyword arguments (``driver.policy_settings``), is what it is built with.
    """
    return _served(spec, settings).policy


def policy_settings(path: Optional[str]) -> dict[str, Any]:
    """The keyword arguments the YAML file at *path* holds; none for ``None``.

    Raises:
        ValueError: If the file holds anything but a mapping with string keys.
    """
    if path is None:
        return {}
    with open(path, encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if settings is None:
        return {}
    if not isinstance(settings, dict) or not all(isinstance(k, str) for k in settings):
        raise ValueError(
            f"driver.policy_settings {path} must hold a mapping of the policy's "
            f"keyword arguments, got {type(settings).__name__}"
        )
    return settings


def _lend_steering(
    config: DriverClientConfig,
    session_uuid: str,
    steering: Optional[Mapping[str, Any]],
) -> None:
    """Lend the policy session *session_uuid*'s ego *steering*, when this run
    serves the policy (``driver.policy``) and it takes one
    (``lend_vehicle_steering``, stl_driver's): the egodriver contract carries
    no steering.  A policy served elsewhere, or one that takes none, gets
    none; a policy that needs it refuses the session.

    A known limit: lending it to a policy in another process needs the
    steering in the contract, a carla-driver-interface session addition
    that stays a superset of alpasim's ``VehicleDefinition``
    (``docs/driver_interface.md``, "Known limit")."""
    if steering is None or config.policy is None:
        if steering is not None:
            logger.debug(
                "the ego's steering is not lent: the policy at %s is served elsewhere",
                config.address,
            )
        return
    _lend(config, "lend_vehicle_steering", session_uuid, steering)


def _lend_vehicle_type(
    config: DriverClientConfig,
    session_uuid: str,
    vehicle_type: Optional[str],
) -> None:
    """Lend the policy session *session_uuid*'s ego CARLA blueprint
    *vehicle_type*, as :func:`_lend_steering` lends its steering: when this
    run serves the policy and it takes one (``lend_vehicle_type``,
    stl_driver's, which drives the vehicle by the tracking errors measured
    for it).  The egodriver contract carries none; a policy served
    elsewhere, or one that takes none, gets none."""
    if vehicle_type is None:
        return
    _lend(config, "lend_vehicle_type", session_uuid, vehicle_type)


def _lend_session_timing(
    config: DriverClientConfig,
    session_uuid: str,
    replan_period_s: float,
    tick_s: float,
) -> None:
    """Lend the policy session *session_uuid*'s timing, as
    :func:`_lend_vehicle_type` lends the ego's blueprint: when this run
    serves the policy and it takes it (``lend_session_timing``, stl_driver's,
    which reckons the ego's response time from it and the vehicle's lag)."""
    _lend(config, "lend_session_timing", session_uuid, replan_period_s, tick_s)


def _lend_actor_range(
    config: DriverClientConfig,
    session_uuid: str,
    range_m: float,
) -> None:
    """Lend the policy session *session_uuid*'s actor range, how far ahead of
    the ego road users are reported (:attr:`~.DriverClientConfig.actor_range_m`),
    as :func:`_lend_session_timing` lends its timing: when this run serves the
    policy and it takes it (``lend_actor_range``, stl_driver's, which holds a
    pass while the way round needs to see farther; #3721).  A policy served
    elsewhere, or one that takes none, gets none, and counts road no reported
    road user covers as empty."""
    _lend(config, "lend_actor_range", session_uuid, range_m)


def _lend(
    config: DriverClientConfig, method: str, session_uuid: str, *args: Any
) -> None:
    """Call the policy this run serves (``driver.policy``) at *method* with
    *session_uuid* and *args*, when it has one: a policy served elsewhere, or
    one without the method, is lent nothing."""
    if config.policy is None:
        return
    lend = getattr(_policy(config.policy, config.policy_settings), method, None)
    if callable(lend):
        lend(session_uuid, *args)


#: The policies whose ``map_dir`` this run set, and to what (:func:`_lend_map_dir`).
_LENT_MAP_DIRS: dict[int, str] = {}


def _lend_map_dir(policy: BaseDriver, map_dir: Optional[str]) -> None:
    """Give a policy the run serves the run's map directory, unless it names its own.

    *map_dir* is ``driver.map_dir`` resolved
    (:attr:`~.DriverClientConfig.map_directory`: the user cache's when it is
    unset, ``None`` when it is false). The policy runs in this process, so the
    run's directory is its own copy: with it the policy gets the map set opened
    as ``ctx.map``, as a policy served elsewhere does by setting ``map_dir``
    itself. A ``map_dir`` the policy set is kept; one this run lent is replaced
    by the next run's.
    """
    if map_dir is None:
        return
    own = policy.map_dir
    if own is not None and _LENT_MAP_DIRS.get(id(policy)) != own:
        if own != map_dir:
            logger.info(
                "policy %s reads its own map_dir %s, not driver.map_dir %s",
                policy.name,
                own,
                map_dir,
            )
        return
    policy.map_dir = map_dir
    _LENT_MAP_DIRS[id(policy)] = map_dir


class _Served:
    """What this process serves of one policy, ``driver.policy`` built with
    ``driver.policy_settings``: the policy, and what reaches it -- the
    servicer the direct transport calls, a server on a local port, a server on
    a Unix socket -- each made when a session first needs it.

    Kept while a session uses it, and after, for the next case to reuse
    without loading the policy again; :func:`_claim` drops it once a session
    opens on another policy and none on this one is open.
    """

    def __init__(self, spec: str, settings: Optional[str]) -> None:
        self.spec = spec
        self.policy: BaseDriver = load_policy(spec, **policy_settings(settings))
        self.servicer: Optional[EgodriverServicer] = None
        self.port: Optional[int] = None
        self.address: Optional[str] = None
        self._servers: list[grpc.Server] = []
        self._directory: Optional[str] = None

    def add_server(self, server: grpc.Server) -> None:
        """Start *server*, or stop it if it does not start, and keep it to stop."""
        _start_or_stop(server)
        if not self._servers:
            # Registered once the entry has something to stop: a case the
            # sweeper forks runs the handlers it registered (#1568).
            atexit.register(self.stop)
        self._servers.append(server)

    def stop(self) -> None:
        """Stop its servers, remove its socket's directory and forget what the
        run lent the policy, so that nothing holds the policy. Safe to call
        more than once."""
        atexit.unregister(self.stop)
        servers, self._servers = self._servers, []
        for server in servers:
            server.stop(None).wait()
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None
        _LENT_MAP_DIRS.pop(id(self.policy), None)
        self.servicer = None
        self.port = None
        self.address = None
        logger.info("Stopped serving policy %r in this process", self.spec)


#: What this process serves, by ``(driver.policy, driver.policy_settings)``.
_SERVED: dict[tuple[str, Optional[str]], _Served] = {}
#: How many open sessions use each of them (:func:`_claim`).
_CLAIMS: dict[tuple[str, Optional[str]], int] = {}
_SERVED_LOCK = threading.RLock()


def _served(spec: str, settings: Optional[str] = None) -> _Served:
    """The *spec* policy built with *settings* as this process serves it,
    loaded on first use: a policy that fails to load is tried again."""
    key = (spec, settings)
    with _SERVED_LOCK:
        served = _SERVED.get(key)
        if served is None:
            served = _SERVED[key] = _Served(spec, settings)
        return served


def _claim(spec: str, settings: Optional[str] = None) -> None:
    """Note that a session opens on the *spec* policy built with *settings*,
    and stop serving every other one no open session uses.

    Each document of a batch names its own settings file, so a process that
    runs many would otherwise keep a policy, its servicer and its server --
    and all they hold, the maps they opened among it -- for every document it
    ran. The policy a session opens on is kept, so consecutive cases on it
    reuse it, and so is every one another open session uses.
    """
    key = (spec, settings)
    with _SERVED_LOCK:
        _CLAIMS[key] = _CLAIMS.get(key, 0) + 1
        stale = [k for k in _SERVED if k != key and not _CLAIMS.get(k)]
        dropped = [_SERVED.pop(k) for k in stale]
    for served in dropped:
        served.stop()


def _release(spec: str, settings: Optional[str] = None) -> None:
    """Note that a session :func:`_claim` noted closed."""
    key = (spec, settings)
    with _SERVED_LOCK:
        left = _CLAIMS.get(key, 0) - 1
        if left > 0:
            _CLAIMS[key] = left
        else:
            _CLAIMS.pop(key, None)


def _stop_serving() -> None:
    """Stop serving every policy, whether a session uses it or not (tests)."""
    with _SERVED_LOCK:
        dropped = list(_SERVED.values())
        _SERVED.clear()
        _CLAIMS.clear()
    for served in dropped:
        served.stop()


def _serve_in_process(spec: str, settings: Optional[str] = None) -> int:
    """Serve the *spec* policy from this process and return its port, one
    server for every session on it (:class:`_Served`)."""
    served = _served(spec, settings)
    with _SERVED_LOCK:
        if served.port is None:
            server, port = build_server(served.policy, port=0, host="localhost")
            served.add_server(server)
            served.port = port
            logger.info("Serving policy %r in this process on port %d", spec, port)
        return served.port


def _start_or_stop(server: grpc.Server) -> None:
    """Start *server*, or stop it if it does not start: nothing keeps the
    failure, so every case retries, and none may leave a server behind
    (#2321)."""
    try:
        server.start()
    except BaseException:
        server.stop(None)
        raise


#: The longest path a Unix socket address may carry (``sun_path``, less its NUL).
_MAX_SOCKET_PATH = 107


def _serve_on_unix_socket(spec: str, settings: Optional[str] = None) -> str:
    """Serve the *spec* policy from this process on a Unix socket; its address,
    one server for every session on it (:class:`_Served`).

    In a directory of its own (``0700``, under ``$TMPDIR``), so runs sharing a node
    -- SLURM tasks, say -- never share a socket, and nothing else can dial it.
    """
    # Loaded before the directory exists: a policy that fails to load leaves none.
    served = _served(spec, settings)
    with _SERVED_LOCK:
        if served.address is not None:
            return served.address
        directory = tempfile.mkdtemp(prefix="acs-policy-")
        if len(os.path.join(directory, "policy.sock")) > _MAX_SOCKET_PATH:
            shutil.rmtree(directory, ignore_errors=True)
            directory = tempfile.mkdtemp(prefix="acs-policy-", dir="/tmp")
        address = f"unix://{os.path.join(directory, 'policy.sock')}"
        try:
            server, _ = build_server(served.policy, host=address)
            served.add_server(server)
        except BaseException:
            # Nothing keeps the failure, so every case retries: leave nothing behind.
            shutil.rmtree(directory, ignore_errors=True)
            raise
        # Removed once the server has stopped (_Served.stop).
        served._directory = directory  # noqa: SLF001
        served.address = address
        logger.info("Serving policy %r in this process on %s", spec, address)
        return address


def _in_process_servicer(
    spec: str, settings: Optional[str] = None
) -> EgodriverServicer:
    """The servicer a server for *spec* would run, for the direct transport,
    one for every session on it (:class:`_Served`)."""
    served = _served(spec, settings)
    with _SERVED_LOCK:
        if served.servicer is None:
            logger.info("Serving policy %r in this process, called directly", spec)
            served.servicer = EgodriverServicer(served.policy)
        return served.servicer


def _in_process_channel(spec: str, settings: Optional[str] = None) -> grpc.Channel:
    """A fresh channel to *spec*'s one servicer, carrying both services a server would.

    One per client: closing it at the end of a scenario leaves the servicer, and the
    policy, to the next.
    """
    from carla_driver_interface.inprocess import InProcessChannel  # noqa: PLC0415

    servicer = _in_process_servicer(spec, settings)
    channel = InProcessChannel(channel_options())
    add_EgodriverServiceServicer_to_server(servicer, channel)
    add_CarlaVehicleServiceServicer_to_server(servicer, channel)
    return channel


def _ftheta_param(lens: DriverCameraLens) -> Any:
    """alpasim's ``FthetaCameraParam`` of *lens*: the camera's frames are drawn
    through it, not through the pinhole of its ``fov``."""
    c, d, e = lens.linear_cde
    return sensorsim_pb2.FthetaCameraParam(
        principal_point_x=lens.principal_point[0],
        principal_point_y=lens.principal_point[1],
        reference_poly=(
            sensorsim_pb2.FthetaCameraParam.PolynomialType.PIXELDIST_TO_ANGLE
            if lens.reference_poly == "pixeldist_to_angle"
            else sensorsim_pb2.FthetaCameraParam.PolynomialType.ANGLE_TO_PIXELDIST
        ),
        pixeldist_to_angle_poly=list(lens.pixeldist_to_angle_poly),
        angle_to_pixeldist_poly=list(lens.angle_to_pixeldist_poly),
        max_angle=lens.max_angle,
        linear_cde=sensorsim_pb2.LinearCde(linear_c=c, linear_d=d, linear_e=e),
    )
