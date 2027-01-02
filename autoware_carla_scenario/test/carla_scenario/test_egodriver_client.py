"""Round-trip tests for the egodriver gRPC client.

A stub policy is served in-process on a real gRPC channel, so these tests exercise the
generated stubs and the message construction end to end without needing an external
driver server or CARLA.
"""

from __future__ import annotations

import math
from concurrent import futures
from typing import Iterator, List

import grpc
import numpy as np
import pytest

from carla_driver_interface.protocol import (
    common_pb2,
    egodriver_pb2,
    egodriver_pb2_grpc,
)
from autoware_carla_scenario.driver.base import (
    DriverCameraConfig,
    DriverClientConfig,
    EgoObservation,
)
from autoware_carla_scenario.driver.egodriver_client import (
    EgoDriverGrpcClient,
    channel_options,
)
from autoware_carla_scenario.driver.geometry import Pose, Trajectory


class _StubPolicy(egodriver_pb2_grpc.EgodriverServiceServicer):
    """Records every request and answers ``drive`` with a canned straight-ahead plan."""

    def __init__(self, *, terminate: bool = False) -> None:
        self.sessions: List[egodriver_pb2.DriveSessionRequest] = []
        self.images: List[egodriver_pb2.RolloutCameraImage] = []
        self.egomotion: List[egodriver_pb2.RolloutEgoTrajectory] = []
        self.routes: List[egodriver_pb2.RouteRequest] = []
        self.ground_truths: List[egodriver_pb2.GroundTruthRequest] = []
        self.drives: List[egodriver_pb2.DriveRequest] = []
        self.closed: List[str] = []
        self._terminate = terminate

    def get_version(self, request, context):  # noqa: ANN001, D102
        return common_pb2.VersionId(version_id="stub", git_hash="0" * 40)

    def start_session(self, request, context):  # noqa: ANN001, D102
        self.sessions.append(request)
        return common_pb2.SessionRequestStatus()

    def close_session(self, request, context):  # noqa: ANN001, D102
        self.closed.append(request.session_uuid)
        return common_pb2.Empty()

    def submit_image_observation(self, request, context):  # noqa: ANN001, D102
        self.images.append(request)
        return common_pb2.Empty()

    def submit_egomotion_observation(self, request, context):  # noqa: ANN001, D102
        self.egomotion.append(request)
        return common_pb2.Empty()

    def submit_route(self, request, context):  # noqa: ANN001, D102
        self.routes.append(request)
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, request, context):  # noqa: ANN001, D102
        self.ground_truths.append(request)
        return common_pb2.Empty()

    def drive(self, request, context):  # noqa: ANN001, D102
        self.drives.append(request)
        plan = Trajectory.empty()
        for index in range(1, 5):
            plan.append(
                request.time_now_us + index * 100_000,
                Pose.from_xyz_yaw(index * 0.8, 0.0, 0.0, 0.0),
            )
        return egodriver_pb2.DriveResponse(
            trajectory=plan.to_proto(),
            terminate_session=self._terminate,
            debug_info=egodriver_pb2.DriveResponse.DebugInfo(
                unstructured_debug_info=b"stub-debug"
            ),
        )


@pytest.fixture
def policy() -> Iterator[_StubPolicy]:
    """Yield a stub policy; the server is torn down afterwards."""
    yield from _serve(_StubPolicy())


@pytest.fixture
def terminating_policy() -> Iterator[_StubPolicy]:
    """Yield a stub policy that asks to end the session."""
    yield from _serve(_StubPolicy(terminate=True))


def _serve(stub: _StubPolicy) -> Iterator[_StubPolicy]:
    """Run *stub* on a real loopback server for the duration of a test."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(stub, server)
    stub.port = server.add_insecure_port("localhost:0")  # type: ignore[attr-defined]
    server.start()
    try:
        yield stub
    finally:
        server.stop(grace=None)


def _client(stub: _StubPolicy, **overrides) -> EgoDriverGrpcClient:
    """Return a client wired to *stub* over a fresh channel."""
    config = DriverClientConfig(
        address=f"localhost:{stub.port}",  # type: ignore[attr-defined]
        timeout_s=10.0,
        cameras=(DriverCameraConfig(logical_id="camera_front_wide_120fov"),),
        **overrides,
    )
    channel = grpc.insecure_channel(config.address, options=channel_options())
    return EgoDriverGrpcClient(config, channel=channel)


def _observation(timestamp_us: int = 0) -> EgoObservation:
    return EgoObservation(
        timestamp_us=timestamp_us,
        pose=Pose.from_xyz_yaw(10.0, 20.0, 0.0, math.radians(45.0)),
        linear_velocity=np.array([5.0, 0.0, 0.0]),
        angular_velocity=np.array([0.0, 0.0, 0.1]),
        linear_acceleration=np.array([1.0, 0.0, 0.0]),
        speed_mps=5.0,
    )


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


def test_start_session_sends_the_camera_rig(policy: _StubPolicy) -> None:
    client = _client(policy)
    try:
        client.start_session("session-1", "Town10HD_Opt")
    finally:
        client.close_session()

    assert len(policy.sessions) == 1
    request = policy.sessions[0]
    assert request.session_uuid == "session-1"
    assert request.debug_info.scene_id == "Town10HD_Opt"

    cameras = request.rollout_spec.vehicle.available_cameras
    assert [camera.logical_id for camera in cameras] == ["camera_front_wide_120fov"]
    intrinsics = cameras[0].intrinsics
    assert intrinsics.resolution_w == 960
    assert intrinsics.resolution_h == 604
    # 960 px across a 120 deg FOV.
    assert intrinsics.opencv_pinhole_param.focal_length_x == pytest.approx(
        960 / (2 * math.tan(math.radians(60.0))), rel=1e-6
    )
    assert intrinsics.opencv_pinhole_param.principal_point_x == pytest.approx(479.5)
    assert intrinsics.opencv_pinhole_param.principal_point_y == pytest.approx(301.5)


def test_camera_specs_take_a_whole_float_size_as_ints(policy: _StubPolicy) -> None:
    """protobuf's integer resolution refuses a float, even 960.0, with a
    TypeError, once the session starts (#1472): the config keeps 960.0 as the
    int 960, so the session starts."""
    cameras = DriverClientConfig.from_mapping(
        {
            "cameras": [
                {
                    "logical_id": "camera_front_wide_120fov",
                    "image_width": 960.0,
                    "image_height": 6.04e2,
                }
            ]
        }
    ).cameras
    config = DriverClientConfig(
        address=f"localhost:{policy.port}",  # type: ignore[attr-defined]
        timeout_s=10.0,
        cameras=cameras,
    )
    client = EgoDriverGrpcClient(
        config,
        channel=grpc.insecure_channel(config.address, options=channel_options()),
    )
    try:
        client.start_session("session-1", "Town10HD_Opt")
    finally:
        client.close_session()
    (camera,) = policy.sessions[0].rollout_spec.vehicle.available_cameras
    assert (camera.intrinsics.resolution_w, camera.intrinsics.resolution_h) == (
        960,
        604,
    )
    with pytest.raises(ValueError, match="image_width must be a whole number"):
        DriverClientConfig.from_mapping({"cameras": [{"image_width": 960.5}]})


def test_a_camera_with_a_lens_is_advertised_as_its_ftheta_lens(
    policy: _StubPolicy,
) -> None:
    """A carla_canvas renderer's fisheye camera reaches the policy as its lens,
    not as the pinhole of its fov."""
    from autoware_carla_scenario.driver.base import DriverCameraLens

    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    lens = DriverCameraLens.from_mapping(COSMOS3_FRONT_WIDE)
    camera = DriverCameraConfig(
        logical_id="camera_front_wide_120fov",
        image_width=832,
        image_height=480,
        lens=lens,
    )
    config = DriverClientConfig(
        address=f"localhost:{policy.port}",  # type: ignore[attr-defined]
        timeout_s=10.0,
        cameras=(camera,),
    )
    client = EgoDriverGrpcClient(
        config,
        channel=grpc.insecure_channel(config.address, options=channel_options()),
    )
    try:
        client.start_session("session-1", "Town10HD_Opt")
    finally:
        client.close_session()

    (advertised,) = policy.sessions[0].rollout_spec.vehicle.available_cameras
    spec = advertised.intrinsics
    assert spec.WhichOneof("camera_param") == "ftheta_param"
    assert (spec.resolution_w, spec.resolution_h) == (832, 480)
    param = spec.ftheta_param
    assert (param.principal_point_x, param.principal_point_y) == pytest.approx(
        (412.641208, 242.790324)
    )
    assert param.reference_poly == param.PolynomialType.PIXELDIST_TO_ANGLE
    assert list(param.angle_to_pixeldist_poly) == pytest.approx(
        COSMOS3_FRONT_WIDE["angle_to_pixeldist_poly"]
    )
    assert list(param.pixeldist_to_angle_poly) == pytest.approx(
        COSMOS3_FRONT_WIDE["pixeldist_to_angle_poly"]
    )
    assert param.max_angle == pytest.approx(1.226783919)
    assert param.linear_cde.linear_c == pytest.approx(1.00234926)


def test_start_session_advertises_the_camera_extrinsics(policy: _StubPolicy) -> None:
    """The advertised ``rig_to_camera`` must carry the configured mount, not the
    protobuf default (identity at the origin).

    The stub declares no contract revision, as a carla-driver-interface 1.x policy
    does not, so the client declares the camera body, as revision 1 reads it."""
    from autoware_carla_scenario.driver.observation import camera_extrinsics_to_rig

    camera = DriverCameraConfig(
        logical_id="camera_front",
        position_x=1.5,
        position_y=0.2,
        position_z=1.6,
        yaw=15.0,
        pitch=-5.0,
    )
    config = DriverClientConfig(
        address=f"localhost:{policy.port}",  # type: ignore[attr-defined]
        timeout_s=10.0,
        cameras=(camera,),
    )
    channel = grpc.insecure_channel(config.address, options=channel_options())
    client = EgoDriverGrpcClient(config, channel=channel)
    try:
        client.start_session("session-1", "scene")
    finally:
        client.close_session()

    advertised = policy.sessions[0].rollout_spec.vehicle.available_cameras[0]
    expected = camera_extrinsics_to_rig(1.5, 0.2, 1.6, 0.0, -5.0, 15.0)
    assert advertised.rig_to_camera.vec.x == pytest.approx(expected.position[0])
    assert advertised.rig_to_camera.vec.y == pytest.approx(expected.position[1])
    assert advertised.rig_to_camera.vec.z == pytest.approx(expected.position[2])
    assert advertised.rig_to_camera.quat.w == pytest.approx(expected.quat_xyzw[3])
    assert advertised.rig_to_camera.quat.z == pytest.approx(expected.quat_xyzw[2])
    # A populated pose is not the protobuf default.
    assert advertised.rig_to_camera.vec.x != pytest.approx(0.0)


def _revision1_policy_sees(policy: _StubPolicy, rear_axle_offset_m: float) -> Pose:
    """Return the camera body a revision-1 *policy* is declared, the session
    started at *rear_axle_offset_m*."""
    camera = DriverCameraConfig(
        logical_id="camera_front",
        position_x=1.5,
        position_y=0.2,
        position_z=1.6,
        yaw=15.0,
        pitch=-5.0,
    )
    config = DriverClientConfig(
        address=f"localhost:{policy.port}",  # type: ignore[attr-defined]
        timeout_s=10.0,
        cameras=(camera,),
    )
    channel = grpc.insecure_channel(config.address, options=channel_options())
    client = EgoDriverGrpcClient(config, channel=channel)
    try:
        client.start_session(
            "session-1", "scene", rear_axle_offset_m=rear_axle_offset_m
        )
    finally:
        client.close_session()
    return Pose.from_proto(
        policy.sessions[-1].rollout_spec.vehicle.available_cameras[0].rig_to_camera
    )


def test_start_session_advertises_the_camera_in_the_rig_off_the_rear_axle(
    policy: _StubPolicy,
) -> None:
    """CARLA mounts the camera relative to the actor origin, the vehicle's
    centre, and the rig origin is the rear axle: the declared camera body is the
    mount moved by the rear-axle offset, as the LiDAR's is (revision 1)."""
    from autoware_carla_scenario.driver.observation import sensor_pose_in_rig

    advertised = _revision1_policy_sees(policy, -1.4)
    expected = sensor_pose_in_rig(1.5, 0.2, 1.6, 0.0, -5.0, 15.0, -1.4)
    assert np.allclose(advertised.position, expected.position, atol=1e-5)
    assert (advertised.rotation * expected.rotation.inv()).magnitude() < 1e-6
    # 1.5 m ahead of the actor origin, which is 1.4 m ahead of the rear axle.
    assert advertised.position[0] == pytest.approx(2.9, abs=1e-5)


def test_start_session_declares_the_ego_box(policy: _StubPolicy) -> None:
    """The vehicle's ``bounding_box`` and ``rig_to_bounding_box``, as alpasim
    declares them; none when the runtime has no box."""
    from autoware_carla_scenario.driver.observation import EgoBox

    client = _client(policy)
    box = EgoBox(
        size_m=(3.8, 1.97, 1.5), rig_to_box=Pose.from_xyz_yaw(1.58, 0.0, 0.75, 0.0)
    )
    client.start_session("session-1", "scene", box=box)
    client.close_session()
    client.start_session("session-2", "scene")
    client.close_session()

    declared, bare = (session.rollout_spec.vehicle for session in policy.sessions)
    assert (declared.bounding_box.size_x, declared.bounding_box.size_y) == (
        pytest.approx(3.8),
        pytest.approx(1.97),
    )
    assert declared.rig_to_bounding_box.vec.x == pytest.approx(1.58)
    assert declared.rig_to_bounding_box.vec.z == pytest.approx(0.75)
    assert not bare.HasField("bounding_box")
    assert not bare.HasField("rig_to_bounding_box")


def test_close_session_is_idempotent(policy: _StubPolicy) -> None:
    client = _client(policy)
    client.start_session("session-1", "scene")
    client.close_session()
    client.close_session()

    assert policy.closed == ["session-1"]
    assert client.session_uuid is None


def test_an_injected_channel_outlives_close_session(policy: _StubPolicy) -> None:
    """A client handed a channel keeps it across sessions: the second session
    goes over the same channel, not to ``config.address`` (#1999)."""
    channel = grpc.insecure_channel(
        f"localhost:{policy.port}",  # type: ignore[attr-defined]
        options=channel_options(),
    )
    # The address reaches nothing: only the injected channel reaches the policy.
    config = DriverClientConfig(address="localhost:1", timeout_s=10.0)
    client = EgoDriverGrpcClient(config, channel=channel)
    try:
        client.start_session("session-1", "scene")
        client.close_session()
        assert id(client._channel) == id(channel)  # no narrowing of `channel`
        assert client._stub is None
        client.start_session("session-2", "scene")
        client.close_session()
    finally:
        channel.close()

    assert [request.session_uuid for request in policy.sessions] == [
        "session-1",
        "session-2",
    ]
    assert policy.closed == ["session-1", "session-2"]
    assert client._target == "an injected channel"


class _RefusesSessions(_StubPolicy):
    """Answers ``get_version`` but refuses every session."""

    def start_session(self, request, context):  # noqa: ANN001, D102
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, "wrong cameras")


def test_a_failed_start_session_closes_the_channel_it_opened() -> None:
    """``_connect`` opened a channel that no ``close_session`` would close, as the
    session never opened: ``start_session`` closes it before re-raising (#1999)."""
    for stub in _serve(_RefusesSessions()):
        config = DriverClientConfig(
            address=f"localhost:{stub.port}",  # type: ignore[attr-defined]
            timeout_s=10.0,
        )
        client = EgoDriverGrpcClient(config)
        with pytest.raises(grpc.RpcError) as raised:
            client.start_session("session-1", "scene")

        assert raised.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert client._channel is None
        assert client._stub is None
        assert client.session_uuid is None


def test_a_failed_start_session_keeps_an_injected_channel() -> None:
    """An injected channel is its owner's to close; the stubs are reset all the same."""
    for stub in _serve(_RefusesSessions()):
        config = DriverClientConfig(
            address=f"localhost:{stub.port}",  # type: ignore[attr-defined]
            timeout_s=10.0,
        )
        channel = grpc.insecure_channel(config.address, options=channel_options())
        client = EgoDriverGrpcClient(config, channel=channel)
        try:
            with pytest.raises(grpc.RpcError):
                client.start_session("session-1", "scene")
            assert id(client._channel) == id(channel)  # no narrowing of `channel`
            assert client._stub is None
        finally:
            channel.close()


def test_calls_before_start_session_raise(policy: _StubPolicy) -> None:
    client = _client(policy)
    with pytest.raises(RuntimeError, match="No driver session is open"):
        client.drive(0, 100_000)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def test_submit_route_sends_rig_frame_waypoints(policy: _StubPolicy) -> None:
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        client.submit_route(1_000, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    finally:
        client.close_session()

    assert len(policy.routes) == 1
    route = policy.routes[0].route
    assert route.timestamp_us == 1_000
    assert [(w.x, w.y, w.z) for w in route.waypoints] == [
        (1.0, 2.0, 3.0),
        (4.0, 5.0, 6.0),
    ]


def test_submit_image_observation(policy: _StubPolicy) -> None:
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        client.submit_image_observation("camera_front_wide_120fov", 10, 20, b"jpeg")
    finally:
        client.close_session()

    assert len(policy.images) == 1
    image = policy.images[0].camera_image
    assert image.logical_id == "camera_front_wide_120fov"
    assert image.frame_start_us == 10
    assert image.frame_end_us == 20
    assert image.image_bytes == b"jpeg"


def test_submit_egomotion_observation(policy: _StubPolicy) -> None:
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        client.submit_egomotion_observation([_observation(42)])
    finally:
        client.close_session()

    assert len(policy.egomotion) == 1
    message = policy.egomotion[0]
    assert len(message.trajectory.poses) == 1
    assert message.trajectory.poses[0].timestamp_us == 42

    restored = Pose.from_proto(message.trajectory.poses[0].pose)
    assert np.allclose(restored.position, [10.0, 20.0, 0.0], atol=1e-5)
    assert restored.yaw == pytest.approx(math.radians(45.0), abs=1e-5)

    assert len(message.dynamic_states) == 1
    assert message.dynamic_states[0].linear_velocity.x == pytest.approx(5.0)


def test_egomotion_history_goes_out_as_one_trajectory(policy: _StubPolicy) -> None:
    """Every tick since the last step rides in one message, one state per pose."""
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        client.submit_egomotion_observation(
            [_observation(0), _observation(50_000), _observation(100_000)]
        )
    finally:
        client.close_session()

    assert len(policy.egomotion) == 1
    message = policy.egomotion[0]
    assert [pose.timestamp_us for pose in message.trajectory.poses] == [
        0,
        50_000,
        100_000,
    ]
    assert len(message.dynamic_states) == 3


def test_an_empty_egomotion_history_is_not_sent(policy: _StubPolicy) -> None:
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        client.submit_egomotion_observation([])
    finally:
        client.close_session()

    assert policy.egomotion == []


def test_submit_recording_ground_truth(policy: _StubPolicy) -> None:
    reference = Trajectory(
        [1_000, 101_000],
        [Pose.from_xyz_yaw(1.0, 0.0, 0.0, 0.0), Pose.from_xyz_yaw(3.0, 0.0, 0.0, 0.0)],
    )
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        client.submit_recording_ground_truth(1_000, reference)
    finally:
        client.close_session()

    assert len(policy.ground_truths) == 1
    message = policy.ground_truths[0]
    assert message.session_uuid == "session-1"
    assert message.ground_truth.timestamp_us == 1_000
    restored = Trajectory.from_proto(message.ground_truth.trajectory)
    assert restored.timestamps_us == [1_000, 101_000]
    assert np.allclose(restored.positions, [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])


# ---------------------------------------------------------------------------
# Drive
# ---------------------------------------------------------------------------


def test_drive_returns_the_policy_plan(policy: _StubPolicy) -> None:
    client = _client(policy)
    try:
        client.start_session("session-1", "scene")
        outcome = client.drive(1_000_000, 1_100_000)
    finally:
        client.close_session()

    assert len(policy.drives) == 1
    assert policy.drives[0].time_now_us == 1_000_000
    assert policy.drives[0].time_query_us == 1_100_000

    assert len(outcome.trajectory) == 4
    assert outcome.trajectory.timestamps_us[0] == 1_100_000
    assert np.allclose(outcome.trajectory.positions[0], [0.8, 0.0, 0.0], atol=1e-5)
    assert outcome.terminate_session is False
    assert outcome.debug_info == b"stub-debug"


class _NonFinitePolicy(_StubPolicy):
    """Answers ``drive`` with the stub's plan, its second pose's quaternion *bad*:
    a ``Pose`` cannot hold one, so the response is edited on the wire."""

    def __init__(self, bad: float) -> None:
        super().__init__()
        self._bad = bad

    def drive(self, request, context):  # noqa: ANN001, D102
        response = super().drive(request, context)
        response.trajectory.poses[1].pose.quat.w = self._bad
        return response


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_quaternion_is_handed_over_as_a_refused_plan(
    bad: float, caplog: pytest.LogCaptureFixture
) -> None:
    """#2839: ``Trajectory.from_proto`` raised (scipy: zero norm quaternions) and
    ended the run; the plan now arrives with that pose not finite, which the
    follower and Autoware's lateral chain refuse, keeping the last plan."""
    from autoware_carla_scenario.driver.control import _plan_is_finite

    stub = _NonFinitePolicy(bad)
    for _ in _serve(stub):
        client = _client(stub)
        try:
            client.start_session("session-1", "scene")
            with caplog.at_level(
                "WARNING", logger="autoware_carla_scenario.driver.egodriver_client"
            ):
                outcomes = [
                    client.drive(i * 100_000, i * 100_000 + 1) for i in range(101)
                ]
        finally:
            client.close_session()
    plan = outcomes[0].trajectory
    assert len(plan) == 4
    assert plan.timestamps_us == [100_000, 200_000, 300_000, 400_000]
    assert not _plan_is_finite(plan, None, None)
    assert np.isnan(plan.positions[1]).all()
    assert np.allclose(
        plan.positions[[0, 2, 3]], [[0.8, 0, 0], [2.4, 0, 0], [3.2, 0, 0]]
    )
    # The first time, then once in a hundred.
    assert [record.getMessage() for record in caplog.records] == [
        "The policy's plan has a non-finite orientation at 1 of its 4 poses (NaN "
        "or infinite); it is refused and the last plan tracked on (%d such plans "
        "so far)" % count
        for count in (1, 101)
    ]


def test_drive_reports_termination(terminating_policy: _StubPolicy) -> None:
    client = _client(terminating_policy)
    try:
        client.start_session("session-1", "scene")
        outcome = client.drive(0, 100_000)
    finally:
        client.close_session()

    assert outcome.terminate_session is True


def test_unreachable_policy_fails_at_start_session() -> None:
    """A dead address must fail immediately, not midway through the scenario."""
    config = DriverClientConfig(address="localhost:1", timeout_s=1.0)
    client = EgoDriverGrpcClient(config)
    with pytest.raises(grpc.RpcError):
        client.start_session("session-1", "scene")
    client.close_session()


@pytest.mark.parametrize("rear_axle_offset_m", [0.0, -1.4])
def test_a_policy_on_contract_revision_2_gets_the_optical_frame(
    rear_axle_offset_m: float,
) -> None:
    """A carla-driver-interface 2.x policy declares revision 2; the client then
    declares its cameras' optical frames and says so with ``start_session``."""
    from carla_driver_interface.contract import (
        CONTRACT_REVISION,
        METADATA_KEY,
        contract_metadata,
    )
    from carla_driver_interface.geometry import body_to_optical

    from autoware_carla_scenario.driver.observation import sensor_pose_in_rig

    class _Revision2(_StubPolicy):
        def get_version(self, request, context):  # noqa: ANN001, D102
            context.send_initial_metadata(contract_metadata())
            return super().get_version(request, context)

        def start_session(self, request, context):  # noqa: ANN001, D102
            self.declared = dict(context.invocation_metadata()).get(METADATA_KEY)
            return super().start_session(request, context)

    policy = _Revision2()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(policy, server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    camera = DriverCameraConfig(
        logical_id="camera_front", position_x=1.5, position_z=1.6, yaw=15.0, pitch=-5.0
    )
    config = DriverClientConfig(
        address=f"localhost:{port}", timeout_s=10.0, cameras=(camera,)
    )
    client = EgoDriverGrpcClient(
        config, channel=grpc.insecure_channel(config.address, options=channel_options())
    )
    try:
        client.start_session(
            "session-1", "scene", rear_axle_offset_m=rear_axle_offset_m
        )
    finally:
        client.close_session()
        server.stop(grace=None)

    assert policy.declared == str(CONTRACT_REVISION)
    advertised = Pose.from_proto(
        policy.sessions[0].rollout_spec.vehicle.available_cameras[0].rig_to_camera
    )
    # The mount is relative to the actor origin; the rig's is the rear axle.
    expected = body_to_optical(
        sensor_pose_in_rig(1.5, 0.0, 1.6, 0.0, -5.0, 15.0, rear_axle_offset_m)
    )
    assert np.allclose(advertised.position, expected.position, atol=1e-5)
    assert (advertised.rotation * expected.rotation.inv()).magnitude() < 1e-6


def test_a_policy_on_an_unknown_contract_revision_is_refused() -> None:
    """A policy newer than this framework's carla-driver-interface fails the session
    at ``start_session`` instead of being handed cameras in the wrong frame."""
    from carla_driver_interface.contract import (
        CONTRACT_REVISION,
        ContractError,
        contract_metadata,
    )

    class _Newer(_StubPolicy):
        def get_version(self, request, context):  # noqa: ANN001, D102
            context.send_initial_metadata(contract_metadata(CONTRACT_REVISION + 1))
            return super().get_version(request, context)

    policy = _Newer()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(policy, server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    config = DriverClientConfig(address=f"localhost:{port}", timeout_s=10.0)
    client = EgoDriverGrpcClient(
        config, channel=grpc.insecure_channel(config.address, options=channel_options())
    )
    try:
        with pytest.raises(ContractError, match="upgrade carla-driver-interface"):
            client.start_session("session-1", "scene")
    finally:
        server.stop(grace=None)

    assert policy.sessions == []


def test_a_carla_driver_interface_policy_sees_the_configured_mount() -> None:
    """End to end against the real servicer: the policy is handed the configured
    mount as its optical frame, the convention it reads in every runtime."""
    from carla_driver_interface.driver import BaseDriver, DriveResult
    from carla_driver_interface.geometry import body_to_optical
    from carla_driver_interface.server import serving

    from autoware_carla_scenario.driver.observation import camera_extrinsics_to_rig

    class _Records(BaseDriver):
        name = "records"

        def on_session_start(self, session) -> None:  # noqa: ANN001
            self.seen = Pose.from_proto(session.cameras["camera_front"].rig_to_camera)

        def drive(self, ctx) -> DriveResult:  # noqa: ANN001
            return DriveResult(trajectory_in_rig=Trajectory.empty())

    policy = _Records()
    camera = DriverCameraConfig(
        logical_id="camera_front", position_x=1.5, position_z=1.6, yaw=15.0, pitch=-5.0
    )
    with serving(policy, port=0, host="127.0.0.1") as port:
        config = DriverClientConfig(
            address=f"127.0.0.1:{port}", timeout_s=10.0, cameras=(camera,)
        )
        client = EgoDriverGrpcClient(config)
        try:
            client.start_session("session-1", "scene")
        finally:
            client.close_session()

    expected = body_to_optical(camera_extrinsics_to_rig(1.5, 0.0, 1.6, 0.0, -5.0, 15.0))
    assert np.allclose(policy.seen.position, expected.position, atol=1e-5)
    assert (policy.seen.rotation * expected.rotation.inv()).magnitude() < 1e-6


def test_a_start_session_that_times_out_leaves_no_session_on_the_policy() -> None:
    """A start whose deadline passes while the policy's ``on_session_start`` runs
    still opened the session on the server: the failure path closes it, so the
    same uuid starts again (#2575).

    ``on_session_start`` blocks until the client has given up (and sent its
    close), rather than sleeping a fixed time: the client's deadline covers the
    version handshake too, so a short sleep against a short deadline would fail
    on a slow runner whenever the handshake alone ran out the clock.
    """
    import threading

    from carla_driver_interface.driver import BaseDriver, DriveResult
    from carla_driver_interface.server import serving

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class _Slow(BaseDriver):
        name = "slow"

        def __init__(self) -> None:
            self.slow = True

        def on_session_start(self, session) -> None:  # noqa: ANN001
            if self.slow:
                entered.set()
                release.wait(timeout=30.0)
                finished.set()

        def drive(self, ctx) -> DriveResult:  # noqa: ANN001
            return DriveResult(trajectory_in_rig=Trajectory.empty())

    policy = _Slow()
    with serving(policy, port=0, host="127.0.0.1") as port:
        address = f"127.0.0.1:{port}"
        client = EgoDriverGrpcClient(
            DriverClientConfig(address=address, timeout_s=2.0, random_seed=1)
        )
        try:
            with pytest.raises(grpc.RpcError) as raised:
                client.start_session("uuid-1", "scene")
        finally:
            release.set()
        assert raised.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        assert entered.is_set(), "the deadline passed before the server started"
        assert client.session_uuid is None
        assert finished.wait(timeout=30.0)

        policy.slow = False
        again = EgoDriverGrpcClient(
            DriverClientConfig(address=address, timeout_s=10.0, random_seed=1)
        )
        try:
            again.start_session("uuid-1", "scene")  # ALREADY_EXISTS if it leaked
            assert again.session_uuid == "uuid-1"
        finally:
            again.close_session()


def test_a_start_refused_as_a_duplicate_uuid_does_not_close_that_session() -> None:
    """ALREADY_EXISTS: the uuid is another client's open session, which the
    refused client's failure path must not close (#2575)."""
    from carla_driver_interface.driver import BaseDriver, DriveResult
    from carla_driver_interface.server import serving

    class _Quiet(BaseDriver):
        name = "quiet"

        def drive(self, ctx) -> DriveResult:  # noqa: ANN001
            return DriveResult(trajectory_in_rig=Trajectory.empty())

    with serving(_Quiet(), port=0, host="127.0.0.1") as port:
        config = DriverClientConfig(
            address=f"127.0.0.1:{port}", timeout_s=10.0, random_seed=1
        )
        owner = EgoDriverGrpcClient(config)
        owner.start_session("uuid-1", "scene")
        try:
            for _ in range(2):  # the second proves the first left it open
                other = EgoDriverGrpcClient(config)
                with pytest.raises(grpc.RpcError) as raised:
                    other.start_session("uuid-1", "scene")
                assert raised.value.code() == grpc.StatusCode.ALREADY_EXISTS
                assert other.session_uuid is None
        finally:
            owner.close_session()


def test_drive_decodes_a_carla_drive_debug_info() -> None:
    from carla_driver_interface.protocol import carla_driver_pb2

    from autoware_carla_scenario.driver.base import DriveOutcome
    from autoware_carla_scenario.driver.egodriver_client import _decode_debug_info

    raw = carla_driver_pb2.CarlaDriveDebugInfo(
        policy_name="p", inference_seconds=0.25, scalars={"a": 1.5}
    ).SerializeToString()
    outcome = DriveOutcome(trajectory=Trajectory.empty())
    _decode_debug_info(raw, outcome)

    assert outcome.policy_name == "p"
    assert outcome.inference_seconds == 0.25
    assert outcome.debug_scalars == {"a": 1.5}


#: A ``policy_name`` (field 1) of one byte that is not UTF-8: upb refuses it
#: with a DecodeError, the pure-Python protobuf with a UnicodeDecodeError.
_NOT_UTF8_DEBUG_INFO = b"\x0a\x01\xff"

_DECODE_NOT_UTF8 = f"""
from autoware_carla_scenario.driver.base import DriveOutcome
from autoware_carla_scenario.driver.egodriver_client import _decode_debug_info
from autoware_carla_scenario.driver.geometry import Trajectory
from google.protobuf.internal import api_implementation

assert api_implementation.Type() == "python", api_implementation.Type()
outcome = DriveOutcome(trajectory=Trajectory.empty())
_decode_debug_info({_NOT_UTF8_DEBUG_INFO!r}, outcome)
assert outcome.policy_name == "" and outcome.debug_scalars == {{}}
"""


def test_debug_info_that_is_not_utf8_is_left_alone() -> None:
    """A payload that does not parse is not the drive's failure, whichever
    protobuf backend refuses it (#2575)."""
    from autoware_carla_scenario.driver.base import DriveOutcome
    from autoware_carla_scenario.driver.egodriver_client import _decode_debug_info

    outcome = DriveOutcome(trajectory=Trajectory.empty())
    _decode_debug_info(_NOT_UTF8_DEBUG_INFO, outcome)

    assert outcome.policy_name == ""
    assert outcome.debug_scalars == {}


def test_debug_info_that_is_not_utf8_is_left_alone_by_pure_python_protobuf() -> None:
    """The pure-Python protobuf raises UnicodeDecodeError, not DecodeError (#2575)."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
    result = subprocess.run(
        [sys.executable, "-c", _DECODE_NOT_UTF8],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_the_egos_steering_is_lent_to_a_policy_this_run_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The egodriver contract carries no steering: a policy the run serves
    itself that takes one is lent it, by session; one served elsewhere, or
    one that takes none, is lent nothing."""
    from autoware_carla_scenario.driver import egodriver_client  # noqa: PLC0415

    lent: list = []

    class Taking:
        def lend_vehicle_steering(self, uuid: str, steering: dict) -> None:  # noqa: D102
            lent.append((uuid, steering))

    served: dict[str, object] = {"policy": Taking()}
    monkeypatch.setattr(
        egodriver_client, "_policy", lambda spec, settings=None: served["policy"]
    )
    steering = {"lock_rad": 1.0}
    egodriver_client._lend_steering(DriverClientConfig(policy="x:Y"), "s1", steering)
    assert lent == [("s1", steering)]
    egodriver_client._lend_steering(DriverClientConfig(), "s2", steering)
    egodriver_client._lend_steering(DriverClientConfig(policy="x:Y"), "s3", None)
    served["policy"] = object()
    egodriver_client._lend_steering(DriverClientConfig(policy="x:Y"), "s4", steering)
    assert lent == [("s1", steering)]


def test_the_egos_blueprint_is_lent_to_a_policy_this_run_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ego's CARLA blueprint is lent as its steering is: to a policy the
    run serves itself that takes one, by session (stl_driver's drives the
    vehicle by the tracking errors measured for it); to no other."""
    from autoware_carla_scenario.driver import egodriver_client  # noqa: PLC0415

    lent: list = []

    class Taking:
        def lend_vehicle_type(self, uuid: str, vehicle_type: str) -> None:  # noqa: D102
            lent.append((uuid, vehicle_type))

    served: dict[str, object] = {"policy": Taking()}
    monkeypatch.setattr(
        egodriver_client, "_policy", lambda spec, settings=None: served["policy"]
    )
    lend = egodriver_client._lend_vehicle_type
    lend(DriverClientConfig(policy="x:Y"), "s1", "vehicle.made.up")
    assert lent == [("s1", "vehicle.made.up")]
    lend(DriverClientConfig(), "s2", "vehicle.made.up")
    lend(DriverClientConfig(policy="x:Y"), "s3", None)
    served["policy"] = object()
    lend(DriverClientConfig(policy="x:Y"), "s4", "vehicle.made.up")
    assert lent == [("s1", "vehicle.made.up")]


def test_the_sessions_timing_is_lent_to_a_policy_this_run_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session's timing is lent as the ego's blueprint is: to a policy
    the run serves itself that takes it, by session; to no other."""
    from autoware_carla_scenario.driver import egodriver_client  # noqa: PLC0415

    lent: list = []

    class Taking:
        def lend_session_timing(self, uuid: str, period: float, tick: float) -> None:  # noqa: D102
            lent.append((uuid, period, tick))

    served: dict[str, object] = {"policy": Taking()}
    monkeypatch.setattr(
        egodriver_client, "_policy", lambda spec, settings=None: served["policy"]
    )
    lend = egodriver_client._lend_session_timing
    lend(DriverClientConfig(policy="x:Y"), "s1", 0.1, 0.05)
    assert lent == [("s1", 0.1, 0.05)]
    lend(DriverClientConfig(), "s2", 0.1, 0.05)
    served["policy"] = object()
    lend(DriverClientConfig(policy="x:Y"), "s3", 0.1, 0.05)
    assert lent == [("s1", 0.1, 0.05)]


def test_the_actor_range_is_lent_to_a_policy_this_run_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """How far road users are reported is lent as the session's timing is:
    to a policy the run serves itself that takes it, by session (stl_driver
    holds a pass while the way round needs to see farther; #3721); to no
    other, which counts the road beyond as empty, as before."""
    from autoware_carla_scenario.driver import egodriver_client  # noqa: PLC0415

    lent: list = []

    class Taking:
        def lend_actor_range(self, uuid: str, range_m: float) -> None:  # noqa: D102
            lent.append((uuid, range_m))

    served: dict[str, object] = {"policy": Taking()}
    monkeypatch.setattr(
        egodriver_client, "_policy", lambda spec, settings=None: served["policy"]
    )
    served_config = DriverClientConfig(policy="x:Y")
    client = egodriver_client.EgoDriverGrpcClient(served_config)
    client.lend_actor_range("s1", 250.0)
    client.close_session()
    assert lent == [("s1", 250.0)]
    egodriver_client._lend_actor_range(DriverClientConfig(), "s2", 250.0)
    served["policy"] = object()
    egodriver_client._lend_actor_range(served_config, "s3", 250.0)
    assert lent == [("s1", 250.0)]
