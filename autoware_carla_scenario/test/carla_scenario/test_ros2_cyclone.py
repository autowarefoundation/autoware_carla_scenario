"""The Cyclone DDS transport against a second DDS participant, in one process.

The peer publishes and reads with the same ROS 2 message types a node on
``rmw_cyclonedds_cpp`` uses, on the ``rt/`` topics such a node maps its names to,
so this exercises the wire path short of an actual ROS 2 node.  Skipped where
the ``ros2`` extra (``cyclonedds``) is not installed.
"""

from __future__ import annotations

import dataclasses

import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, TypeVar, cast

import numpy as np
import pytest

cyclonedds = pytest.importorskip("cyclonedds")

from cyclonedds.core import DDSException  # noqa: E402
from cyclonedds.domain import DomainParticipant  # noqa: E402
from cyclonedds.pub import DataWriter  # noqa: E402
from cyclonedds.sub import DataReader  # noqa: E402
from cyclonedds.topic import Topic  # noqa: E402

from autoware_carla_scenario.driver.geometry import Pose  # noqa: E402
from autoware_carla_scenario.ros2 import (  # noqa: E402
    CameraFrame,
    CommandSourceConfig,
    Ros2CameraConfig,
    ControlCommand,
    EgoState,
    Ros2EgoConfig,
    SteerAccelCommand,
    TrajectoryCommand,
)
from autoware_carla_scenario.ros2 import messages as msg  # noqa: E402
from autoware_carla_scenario.ros2.commands import (  # noqa: E402
    Command,
    CommandArbiter,
    command_is_finite,
)
from autoware_carla_scenario.ros2.cyclone import (  # noqa: E402
    CycloneRos2Transport,
    _qos,
    ros_time,
    trajectory_from_message,
)

T = TypeVar("T")

#: How long discovery and delivery may take on loopback.
_TIMEOUT_S = 10.0


def _domain() -> int:
    # One domain per worker process, so parallel runs never see each other.
    return 100 + os.getpid() % 100


def _until(produce: Callable[[], List[T]], count: int = 1) -> List[T]:
    deadline = time.monotonic() + _TIMEOUT_S
    collected: List[T] = []
    while time.monotonic() < deadline:
        collected.extend(produce())
        if len(collected) >= count:
            return collected
        time.sleep(0.02)
    return collected


@pytest.fixture
def loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unicast on loopback: a CI runner's network may carry no multicast.
    monkeypatch.setenv(
        "CYCLONEDDS_URI",
        "<CycloneDDS><Domain id='any'><General><Interfaces>"
        "<NetworkInterface address='127.0.0.1'/></Interfaces>"
        "<AllowMulticast>false</AllowMulticast></General>"
        "<Discovery><ParticipantIndex>auto</ParticipantIndex>"
        "<Peers><Peer address='127.0.0.1'/></Peers></Discovery>"
        "</Domain></CycloneDDS>",
    )


def _config(domain: int) -> Ros2EgoConfig:
    return Ros2EgoConfig(
        domain_id=domain,
        clock_topic="/clock",
        cameras=(
            Ros2CameraConfig(
                logical_id="main_cam",
                topic="/carla/hero/main_cam/image",
                frame_id="main_cam",
            ),
        ),
        sources=(
            CommandSourceConfig(
                name="vp",
                kind="steer_accel",
                steering_topic="/vehicle/steering_cmd",
                acceleration_topic="/vehicle/throttle_cmd",
            ),
            CommandSourceConfig(
                name="si", kind="control", topic="/control/command/control_cmd"
            ),
            CommandSourceConfig(
                name="planner", kind="trajectory", topic="/planning/trajectory"
            ),
        ),
    )


def _state(stamp_us: int) -> EgoState:
    return EgoState(
        stamp_us=stamp_us,
        pose=Pose.from_xyz_yaw(1.0, 2.0, 0.0, 0.5),
        linear_velocity=np.array([3.0, 0.0, 0.0]),
        angular_velocity=np.array([0.0, 0.0, 0.1]),
        speed_mps=3.0,
        steering_tire_angle_rad=0.05,
    )


def test_ros_time_splits_microseconds() -> None:
    stamp = ros_time(12_250_000)
    assert (stamp.sec, stamp.nanosec) == (12, 250_000_000)
    stamp = ros_time(999_999)
    assert (stamp.sec, stamp.nanosec) == (0, 999_999_000)


def _two_point_trajectory(orientation: msg.Quaternion) -> msg.Trajectory:
    return msg.Trajectory(
        header=msg.Header(stamp=msg.Time(sec=1)),
        points=cast(
            Any,
            [
                msg.TrajectoryPoint(longitudinal_velocity_mps=5.0),
                msg.TrajectoryPoint(
                    time_from_start=msg.Duration(nanosec=100_000_000),
                    pose=msg.Pose(position=msg.Point(x=0.5), orientation=orientation),
                    longitudinal_velocity_mps=5.0,
                ),
            ],
        ),
    )


@pytest.mark.parametrize(
    "orientation",
    [
        msg.Quaternion(w=math.nan),
        msg.Quaternion(z=math.nan, w=1.0),
        msg.Quaternion(w=math.inf),
    ],
)
def test_a_non_finite_trajectory_orientation_is_refused_not_raised(
    orientation: msg.Quaternion,
) -> None:
    # A NaN quaternion used to raise scipy's "zero norm" ValueError out of the
    # conversion, so out of poll() and the entity's tick, ending the run.
    command = trajectory_from_message(_two_point_trajectory(orientation))
    assert not command_is_finite(command)
    source = CommandSourceConfig(name="planner", kind="trajectory", topic="/t")
    assert not CommandArbiter([source]).observe("planner", command, 0)


@pytest.mark.parametrize("x", [1e303, -1e303, 1.0000001e8])
def test_a_trajectory_position_beyond_any_map_is_refused_not_raised(
    x: float,
) -> None:
    """#4088's repro: a finite but huge position passed, and timing the plan from
    its speeds (its time_from_start left at zero) raised ``OverflowError``."""
    points = [
        msg.TrajectoryPoint(
            pose=msg.Pose(position=msg.Point(x=position)),
            longitudinal_velocity_mps=5.0,
        )
        for position in (0.0, x)
    ]
    command = trajectory_from_message(msg.Trajectory(points=cast(Any, points)))
    assert not command_is_finite(command)
    source = CommandSourceConfig(name="planner", kind="trajectory", topic="/t")
    assert not CommandArbiter([source]).observe("planner", command, 0)


#: The largest component whose square does not overflow: ``sqrt(DBL_MAX)``.
_QUAT_EDGE = math.sqrt(sys.float_info.max)


@pytest.mark.parametrize(
    "orientation",
    [
        # The issue's repro.
        msg.Quaternion(x=1e200, w=1.0),
        msg.Quaternion(w=-1e300),
        # One step past the edge: its square overflows.
        msg.Quaternion(x=math.nextafter(_QUAT_EDGE, math.inf), w=1.0),
        # x and y at the edge: their squares' sum overflows.
        msg.Quaternion(x=_QUAT_EDGE, y=_QUAT_EDGE),
    ],
)
def test_a_trajectory_orientation_too_large_to_normalise_is_refused_not_raised(
    orientation: msg.Quaternion,
) -> None:
    # #4086: finite, but its norm overflows, and Pose raised "expected a finite
    # quaternion" out of the conversion, so out of poll(), ending the run.
    command = trajectory_from_message(_two_point_trajectory(orientation))
    assert not command_is_finite(command)
    pose = command.points[1].pose
    assert np.isnan(pose.position).all()
    np.testing.assert_array_equal(pose.quat_xyzw, [0.0, 0.0, 0.0, 1.0])
    # The other point is untouched.
    assert np.isfinite(command.points[0].pose.position).all()
    source = CommandSourceConfig(name="planner", kind="trajectory", topic="/t")
    assert not CommandArbiter([source]).observe("planner", command, 0)


def test_a_trajectory_orientation_at_the_overflow_edge_is_kept() -> None:
    command = trajectory_from_message(
        _two_point_trajectory(msg.Quaternion(x=_QUAT_EDGE, w=1.0))
    )
    assert command_is_finite(command)
    pose = command.points[1].pose
    np.testing.assert_allclose(pose.position, [0.5, 0.0, 0.0])
    np.testing.assert_allclose(pose.quat_xyzw, [1.0, 0.0, 0.0, 0.0], atol=1e-150)


def test_a_zero_trajectory_orientation_is_the_identity() -> None:
    command = trajectory_from_message(_two_point_trajectory(msg.Quaternion(w=0.0)))
    assert command_is_finite(command)
    pose = command.points[1].pose
    np.testing.assert_allclose(pose.position, [0.5, 0.0, 0.0])
    np.testing.assert_array_equal(pose.quat_xyzw, [0.0, 0.0, 0.0, 1.0])


def test_a_finite_trajectory_orientation_is_kept() -> None:
    half = math.sqrt(0.5)
    command = trajectory_from_message(
        _two_point_trajectory(msg.Quaternion(z=half, w=half))
    )
    assert command_is_finite(command)
    pose = command.points[1].pose
    np.testing.assert_allclose(pose.position, [0.5, 0.0, 0.0])
    np.testing.assert_allclose(pose.quat_xyzw, [0.0, 0.0, half, half])


def test_dds_topic_names_follow_rmw_cyclonedds() -> None:
    assert msg.dds_topic("/vehicle/speed") == "rt/vehicle/speed"


def test_state_reaches_a_ros_2_style_reader(loopback: None) -> None:
    domain = _domain()
    transport = CycloneRos2Transport(_config(domain))
    transport.open()
    try:
        peer = DomainParticipant(domain)
        odometry = DataReader(
            peer,
            Topic(peer, "rt/localization/kinematic_state", msg.Odometry),
            qos=_qos(4),
        )
        speed = DataReader(
            peer, Topic(peer, "rt/vehicle/speed", msg.Float64), qos=_qos(4)
        )
        clock = DataReader(peer, Topic(peer, "rt/clock", msg.Clock), qos=_qos(4))
        steering = DataReader(
            peer,
            Topic(peer, "rt/vehicle/status/steering_status", msg.SteeringReport),
            qos=_qos(4),
        )

        def publish_and_take() -> List[msg.Odometry]:
            transport.publish_state(_state(12_500_000))
            return list(odometry.take(4))

        (sample, *_) = _until(publish_and_take)
        assert (sample.header.stamp.sec, sample.header.stamp.nanosec) == (
            12,
            500_000_000,
        )
        assert sample.header.frame_id == "map"
        assert sample.child_frame_id == "base_link"
        assert sample.pose.pose.position.x == pytest.approx(1.0)
        assert sample.pose.pose.position.y == pytest.approx(2.0)
        assert sample.twist.twist.linear.x == pytest.approx(3.0)
        assert sample.twist.twist.angular.z == pytest.approx(0.1)

        assert _until(lambda: list(speed.take(4)))[0].data == pytest.approx(3.0)
        assert _until(lambda: list(clock.take(4)))[0].clock.sec == 12
        assert _until(lambda: list(steering.take(4)))[0].steering_tire_angle == (
            pytest.approx(0.05)
        )
    finally:
        transport.close()


def test_commands_from_ros_2_style_writers_are_taken(loopback: None) -> None:
    domain = _domain()
    transport = CycloneRos2Transport(_config(domain))
    transport.open()
    try:
        peer = DomainParticipant(domain)
        steer = DataWriter(
            peer, Topic(peer, "rt/vehicle/steering_cmd", msg.Float64), qos=_qos(1)
        )
        accel = DataWriter(
            peer, Topic(peer, "rt/vehicle/throttle_cmd", msg.Float64), qos=_qos(1)
        )
        control = DataWriter(
            peer,
            Topic(peer, "rt/control/command/control_cmd", msg.Control),
            qos=_qos(1),
        )
        trajectory = DataWriter(
            peer, Topic(peer, "rt/planning/trajectory", msg.Trajectory), qos=_qos(1)
        )

        def publish_and_poll():
            steer.write(msg.Float64(data=0.1))
            accel.write(msg.Float64(data=-0.5))
            control.write(
                msg.Control(
                    lateral=msg.Lateral(steering_tire_angle=0.2),
                    longitudinal=msg.Longitudinal(
                        velocity=4.0, acceleration=-3.0, jerk=1.5, is_defined_jerk=True
                    ),
                )
            )
            trajectory.write(
                msg.Trajectory(
                    header=msg.Header(stamp=msg.Time(sec=3, nanosec=0)),
                    points=[
                        msg.TrajectoryPoint(
                            time_from_start=msg.Duration(
                                sec=0, nanosec=i * 100_000_000
                            ),
                            pose=msg.Pose(position=msg.Point(x=float(i))),
                            longitudinal_velocity_mps=2.0,
                        )
                        for i in range(3)
                    ],
                )
            )
            return transport.poll()

        received = _until(publish_and_poll, count=3)
        by_source: Dict[str, Command] = {}
        for name, command in received:
            by_source.setdefault(name, command)
        assert set(by_source) == {"vp", "si", "planner"}

        assert by_source["vp"] == SteerAccelCommand(0.1, -0.5)
        control_command = by_source["si"]
        assert isinstance(control_command, ControlCommand)
        # float32 on the wire.
        assert control_command.steering_tire_angle_rad == pytest.approx(0.2)
        assert (
            control_command.velocity_mps,
            control_command.acceleration_mps2,
            control_command.jerk_mps3,
        ) == (4.0, -3.0, 1.5)
        plan = by_source["planner"]
        assert isinstance(plan, TrajectoryCommand)
        assert plan.stamp_us == 3_000_000
        assert [point.pose.position[0] for point in plan.points] == [0.0, 1.0, 2.0]
        assert [point.time_from_start_us for point in plan.points] == [
            0,
            100_000,
            200_000,
        ]
    finally:
        transport.close()


def test_turn_indicators_go_both_ways_as_autoware_s_messages(loopback: None) -> None:
    domain = _domain()
    transport = CycloneRos2Transport(_config(domain))
    transport.open()
    try:
        peer = DomainParticipant(domain)
        command = DataWriter(
            peer,
            Topic(
                peer,
                "rt/control/command/turn_indicators_cmd",
                msg.TurnIndicatorsCommand,
            ),
            qos=_qos(1),
        )
        report = DataReader(
            peer,
            Topic(
                peer,
                "rt/vehicle/status/turn_indicators_status",
                msg.TurnIndicatorsReport,
            ),
            qos=_qos(4),
        )

        def publish_and_poll() -> List[int]:
            command.write(msg.TurnIndicatorsCommand(command=2))
            taken = transport.poll_turn_indicators()
            return [] if taken is None else [taken]

        assert _until(publish_and_poll)[0] == 2

        def publish_and_take() -> List[msg.TurnIndicatorsReport]:
            transport.publish_state(
                dataclasses.replace(_state(1_000_000), turn_indicators=3)
            )
            return list(report.take(4))

        assert _until(publish_and_take)[0].report == 3
    finally:
        transport.close()


def test_close_is_idempotent_and_open_twice_joins_once(loopback: None) -> None:
    transport = CycloneRos2Transport(_config(_domain()))
    transport.open()
    transport.open()
    transport.close()
    transport.close()
    assert transport.poll() == []


def test_a_writer_going_away_is_not_a_command(loopback: None) -> None:
    """A node that shuts down leaves a sample with no data, which is skipped."""
    domain = _domain()
    transport = CycloneRos2Transport(_config(domain))
    transport.open()
    try:
        peer = DomainParticipant(domain)
        control = DataWriter(
            peer,
            Topic(peer, "rt/control/command/control_cmd", msg.Control),
            qos=_qos(1),
        )
        sample = msg.Control(longitudinal=msg.Longitudinal(velocity=4.0))

        def publish_and_poll():
            control.write(sample)
            return transport.poll()

        assert _until(publish_and_poll)
        control.dispose(sample)
        control.unregister_instance(sample)
        # Loopback delivers in milliseconds: long enough for the dataless
        # sample to reach the transport and be taken, and skipped.
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            assert transport.poll() == []
            time.sleep(0.02)
        # And the source still works after it.
        assert _until(publish_and_poll)
    finally:
        transport.close()


def test_an_image_is_written_as_its_sequence_form_would_be() -> None:
    """``data`` as one bytes block, on the wire exactly as ``sequence<uint8>``."""
    pixels = bytes(range(256)) * 3
    image = msg.Image(
        header=msg.Header(stamp=ros_time(1_500_000), frame_id="main_cam"),
        height=2,
        width=96,
        encoding="bgra8",
        step=384,
        data=cast(Any, pixels),
    )
    as_list = msg.Image(**{**image.__dict__, "data": list(pixels)})
    wire = image.serialize(use_version_2=False)
    assert wire == super(msg.Image, as_list).serialize(use_version_2=False)
    assert bytes(cast(Any, msg.Image.deserialize(wire).data)) == pixels


def test_a_camera_frame_reaches_a_ros_2_style_reader(loopback: None) -> None:
    domain = _domain()
    transport = CycloneRos2Transport(_config(domain))
    transport.open()
    try:
        peer = DomainParticipant(domain)
        images = DataReader(
            peer,
            Topic(peer, "rt/carla/hero/main_cam/image", msg.Image),
            qos=_qos(1),
        )
        pixels = bytes(range(256)) * (1280 * 720 * 4 // 256)

        def publish_and_take() -> List[msg.Image]:
            transport.publish_image(
                CameraFrame(
                    camera=0, stamp_us=2_100_000, width=1280, height=720, bgra=pixels
                )
            )
            return list(images.take(1))

        (sample, *_) = _until(publish_and_take)
        assert (sample.header.stamp.sec, sample.header.stamp.nanosec) == (
            2,
            100_000_000,
        )
        assert sample.header.frame_id == "main_cam"
        assert (sample.width, sample.height, sample.step) == (1280, 720, 5120)
        assert sample.encoding == "bgra8"
        assert bytes(cast(Any, sample.data)) == pixels
    finally:
        transport.close()


@pytest.mark.parametrize("failing", [1, 3, 6, 9, 11])
def test_a_failed_open_leaves_nothing_behind(
    loopback: None, monkeypatch: pytest.MonkeyPatch, failing: int
) -> None:
    """open() builds everything or nothing (#1870): a topic Cyclone refuses
    half-way leaves no participant, so a second open() tries again rather than
    returning with no command readers."""
    from autoware_carla_scenario.ros2 import cyclone

    made: List[Any] = []

    def topic(participant: Any, name: str, message_type: Any) -> Topic:
        if len(made) + 1 == failing:
            raise RuntimeError(f"topic {failing} refused")
        made.append(Topic(participant, name, message_type))
        return made[-1]

    monkeypatch.setattr(cyclone, "Topic", topic)
    transport = CycloneRos2Transport(_config(_domain()))
    with pytest.raises(RuntimeError, match="refused"):
        transport.open()
    assert transport._participant is None
    assert transport._publishers == []
    assert transport._image_writers == []
    assert transport._drains == []
    assert transport._turn_indicators is None
    # The topics made before the failure went with the participant, deleted
    # at once rather than when the traceback goes.
    for made_topic in made:
        with pytest.raises(DDSException):
            made_topic.get_qos()
    count = len(made)
    with pytest.raises(RuntimeError, match="refused"):
        transport.open()
    assert transport._participant is None
    made.clear()

    monkeypatch.setattr(cyclone, "Topic", Topic)
    transport.open()
    try:
        assert transport._participant is not None
        assert len(transport._drains) == 3
        assert transport._turn_indicators is not None
        assert count == failing - 1
    finally:
        transport.close()
