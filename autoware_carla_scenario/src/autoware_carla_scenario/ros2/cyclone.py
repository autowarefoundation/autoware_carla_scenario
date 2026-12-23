"""The ROS 2 ego transport on Cyclone DDS's Python binding.

Joins :attr:`~.config.Ros2EgoConfig.domain_id` as a plain DDS participant and
exchanges samples with ROS 2 nodes on ``rmw_cyclonedds_cpp`` through the types in
:mod:`.messages`.  Cyclone reads ``CYCLONEDDS_URI`` as a ROS 2 node does, so the
same configuration file (interfaces, peers, fragment size) applies to both.

Imports ``cyclonedds`` (the ``ros2`` extra).
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
from cyclonedds.core import Policy, Qos
from cyclonedds.domain import DomainParticipant
from cyclonedds.internal import InvalidSample
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from cyclonedds.util import duration

from ..constants import US_PER_S
from ..driver.geometry import Pose
from . import messages as msg
from .commands import (
    Command,
    ControlCommand,
    EgoState,
    SteerAccelPairer,
    TrajectoryCommand,
    TrajectoryCommandPoint,
)
from .config import CommandSourceConfig, Ros2EgoConfig
from .transport import CameraFrame, Received, Ros2EgoTransport

logger = logging.getLogger(__name__)

__all__ = [
    "CycloneRos2Transport",
    "control_from_message",
    "odometry_message",
    "ros_time",
    "trajectory_from_message",
]

#: Samples a ``steer_accel`` reader keeps between polls: a little depth keeps
#: a burst (two cycles between two ticks) from being lost before the pairing
#: sees it; the pairing itself holds at most one unmatched sample.  The other kinds keep
#: one, the newest, which is all the arbiter uses.
_PAIRED_DEPTH: int = 4

#: Seconds between two warnings that a ``steer_accel`` source dropped samples.
_DROP_REPORT_INTERVAL_S: float = 10.0


def _take(reader: DataReader, depth: int) -> List[Any]:
    """The reader's new samples, without the ones that carry no data.

    A writer that goes away -- a node shut down, a process killed -- leaves an
    instance-state change behind, which Cyclone hands over as an
    ``InvalidSample``.
    """
    return [
        sample for sample in reader.take(depth) if not isinstance(sample, InvalidSample)
    ]


def _source_ns(sample: Any) -> int:
    """When the sample was written, in the writer's clock (ns)."""
    return int(sample.sample_info.source_timestamp)


def _qos(depth: int) -> Qos:
    # ROS 2's default profile (reliable, volatile, keep last), in XCDR1 -- the
    # representation rmw_cyclonedds_cpp writes, and the one a static-peer
    # embedded participant is most likely to read.
    return Qos(
        Policy.Reliability.Reliable(duration(milliseconds=100)),
        Policy.Durability.Volatile,
        Policy.History.KeepLast(depth),
        Policy.DataRepresentation(use_cdrv0_representation=True),
    )


def _reader(
    participant: DomainParticipant, name: str, message_type: Any, depth: int
) -> DataReader:
    return DataReader(
        participant,
        Topic(participant, msg.dds_topic(name), message_type),
        qos=_qos(depth),
    )


def ros_time(microseconds: int) -> msg.Time:
    """Return *microseconds* as a ``builtin_interfaces/msg/Time``."""
    sec, remainder = divmod(int(microseconds), US_PER_S)
    return msg.Time(sec=sec, nanosec=remainder * 1000)


def _microseconds(time: Any) -> int:
    return int(time.sec) * US_PER_S + int(time.nanosec) // 1000


def odometry_message(
    state: EgoState, stamp: msg.Time, frame_id: str, child_frame_id: str
) -> msg.Odometry:
    """Return the ``nav_msgs/msg/Odometry`` for *state*, stamped *stamp*."""
    x, y, z = (float(v) for v in state.pose.position)
    qx, qy, qz, qw = (float(v) for v in state.pose.quat_xyzw)
    lx, ly, lz = (float(v) for v in state.linear_velocity)
    ax, ay, az = (float(v) for v in state.angular_velocity)
    return msg.Odometry(
        header=msg.Header(stamp=stamp, frame_id=frame_id),
        child_frame_id=child_frame_id,
        pose=msg.PoseWithCovariance(
            pose=msg.Pose(
                position=msg.Point(x=x, y=y, z=z),
                orientation=msg.Quaternion(x=qx, y=qy, z=qz, w=qw),
            )
        ),
        twist=msg.TwistWithCovariance(
            twist=msg.Twist(
                linear=msg.Vector3(x=lx, y=ly, z=lz),
                angular=msg.Vector3(x=ax, y=ay, z=az),
            )
        ),
    )


def _pose(pose: msg.Pose) -> Pose:
    """*pose* as a :class:`Pose`; one whose quaternion cannot be normalised
    becomes a NaN position with the identity rotation.

    A quaternion cannot be normalised when the sum of its squared components is
    not finite: a NaN or infinite component (#2839), or finite components so
    large that the sum overflows (one beyond about ``1.34e154``, or several near
    it, #4086).  ``Pose`` cannot be trusted with one -- depending on the
    ``carla-driver-interface`` version it raises, which would escape
    :meth:`CycloneRos2Transport.poll` and end the run, or silently makes a
    degenerate rotation of it.  A NaN position ``Pose`` carries, and
    :func:`~.commands.command_is_finite` refuses the command for it, as for a NaN
    position (#2839 did the same for a driver policy's plan).  An all-zero
    quaternion is the identity, as ``Pose`` makes it.
    """
    p, q = pose.position, pose.orientation
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    # The naive sum of squares (what carla-driver-interface 2.10's Pose refuses
    # when it is not finite), not math.hypot, which stays finite where the
    # squares overflow.  NaN or infinite for a NaN or infinite component too.
    if not math.isfinite(x * x + y * y + z * z + w * w):
        return Pose(np.full(3, np.nan), np.array([0.0, 0.0, 0.0, 1.0]))
    return Pose(
        np.array([p.x, p.y, p.z], dtype=np.float64),
        np.array([x, y, z, w], dtype=np.float64),
    )


def control_from_message(message: msg.Control) -> ControlCommand:
    """Return the command an ``autoware_control_msgs/msg/Control`` carries."""
    longitudinal = message.longitudinal
    return ControlCommand(
        steering_tire_angle_rad=float(message.lateral.steering_tire_angle),
        velocity_mps=float(longitudinal.velocity),
        acceleration_mps2=float(longitudinal.acceleration),
        jerk_mps3=float(longitudinal.jerk) if longitudinal.is_defined_jerk else None,
    )


def trajectory_from_message(message: msg.Trajectory) -> TrajectoryCommand:
    """Return the plan an ``autoware_planning_msgs/msg/Trajectory`` carries."""
    points = tuple(
        TrajectoryCommandPoint(
            time_from_start_us=_microseconds(point.time_from_start),
            pose=_pose(point.pose),
            velocity_mps=float(point.longitudinal_velocity_mps),
            acceleration_mps2=float(point.acceleration_mps2),
        )
        for point in cast(List[msg.TrajectoryPoint], message.points)
    )
    return TrajectoryCommand(
        stamp_us=_microseconds(message.header.stamp), points=points
    )


#: The single-topic command kinds: their message type and its conversion.
_SINGLE_TOPIC_KINDS: Dict[str, Tuple[Any, Callable[[Any], Command]]] = {
    "trajectory": (msg.Trajectory, trajectory_from_message),
    "control": (msg.Control, control_from_message),
}

#: Reads one source's new samples into commands.
_Drain = Callable[[], List[Command]]


def _source_drain(
    participant: DomainParticipant, source: CommandSourceConfig
) -> _Drain:
    if source.kind in _SINGLE_TOPIC_KINDS:
        message_type, convert = _SINGLE_TOPIC_KINDS[source.kind]
        reader = _reader(participant, source.topic, message_type, 1)

        def drain_newest() -> List[Command]:
            return [convert(sample) for sample in _take(reader, 1)]

        return drain_newest

    window_s = source.pair_window_s
    # At least 1 ns: a positive window below half a nanosecond would round
    # to zero, which never pairs two halves written apart (#2664).
    pairer = SteerAccelPairer(
        None if window_s is None else max(1, int(round(window_s * 1_000_000_000)))
    )
    steering = _reader(participant, source.steering_topic, msg.Float64, _PAIRED_DEPTH)
    acceleration = _reader(
        participant, source.acceleration_topic, msg.Float64, _PAIRED_DEPTH
    )
    drops = _DropReport(source.name)

    def drain_pairs() -> List[Command]:
        # Both topics' samples in the order they were written, so a poll that
        # holds two cycles, or half of one, still pairs each cycle with itself
        # (#688).  Steering first on a tie; a topic's own samples keep the
        # order they were taken in (a stable sort, not ordered by value).
        written: List[Tuple[int, int, float]] = [
            (_source_ns(sample), 0, float(sample.data))
            for sample in _take(steering, _PAIRED_DEPTH)
        ] + [
            (_source_ns(sample), 1, float(sample.data))
            for sample in _take(acceleration, _PAIRED_DEPTH)
        ]
        written.sort(key=lambda entry: (entry[0], entry[1]))
        commands: List[Command] = []
        for stamp_ns, topic, value in written:
            paired = (
                pairer.steering(value, stamp_ns)
                if topic == 0
                else pairer.acceleration(value, stamp_ns)
            )
            if paired is not None:
                commands.append(paired)
        drops.report(pairer)
        return commands

    return drain_pairs


class _DropReport:
    """Warns, at most every :data:`_DROP_REPORT_INTERVAL_S`, that a
    ``steer_accel`` source's pairing dropped halves, so a window that does not
    fit the publisher (every cycle dropped, the ego left without commands)
    shows in the log instead of failing silently."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._reported = 0
        self._reported_at: Optional[float] = None

    def report(self, pairer: SteerAccelPairer) -> None:
        dropped = pairer.dropped - self._reported
        if dropped <= 0:
            return
        now = time.monotonic()
        if (
            self._reported_at is not None
            and now - self._reported_at < _DROP_REPORT_INTERVAL_S
        ):
            return
        window_ns = pairer.window_ns
        logger.warning(
            "command source %r: dropped %d steering/acceleration sample(s) "
            "with no partner written within %s of them; if this persists, the "
            "publisher writes a cycle's two halves further apart than that, "
            "so set pair_window_s (docs/ros2.md)",
            self._name,
            dropped,
            "(unmeasured)" if window_ns is None else f"{window_ns / 1e6:.1f} ms",
        )
        self._reported = pairer.dropped
        self._reported_at = now


#: Builds one state topic's sample from the ego's state and its stamp.
_Build = Callable[[EgoState, msg.Time], Any]


class CycloneRos2Transport(Ros2EgoTransport):
    """Publishes the ego's state and reads its commands over Cyclone DDS.

    Args:
        config: Topics, domain and command sources.
    """

    _participant: Optional[DomainParticipant]
    _publishers: List[Tuple[DataWriter, _Build]]
    _image_writers: List[DataWriter]
    _drains: List[Tuple[str, _Drain]]
    _turn_indicators: Optional[DataReader]

    def __init__(self, config: Ros2EgoConfig) -> None:
        super().__init__(config)
        self._participant = None
        self._publishers = []
        self._image_writers = []
        self._drains = []
        self._turn_indicators = None

    def open(self) -> None:
        """Join the domain and create every writer and reader, or none.

        All or nothing: the handles are kept only once everything is made.
        If a step fails -- Cyclone refusing a topic, say -- the participant,
        and with it every entity made so far, is deleted and the error
        raised, so a later :meth:`open` starts afresh instead of finding a
        participant and returning with no command readers (#1870).
        """
        if self._participant is not None:
            return
        participant = DomainParticipant(self._config.domain_id)
        try:
            self._build(participant)
        except BaseException:
            self.close()
            # Deleted now, not when the traceback, whose frames hold it,
            # goes.  Deleting a participant deletes every entity it owns, and
            # Entity.__del__ deletes once: it does nothing when the object is
            # collected later.
            participant.__del__()
            raise
        self._participant = participant

    def _build(self, participant: DomainParticipant) -> None:
        """Create the writers and readers in *participant* and keep them."""
        config = self._config
        state_topics: Tuple[Tuple[Optional[str], Any, _Build], ...] = (
            (
                config.kinematic_state_topic,
                msg.Odometry,
                lambda state, stamp: odometry_message(
                    state, stamp, config.frame_id, config.child_frame_id
                ),
            ),
            (
                config.steering_status_topic,
                msg.SteeringReport,
                lambda state, stamp: msg.SteeringReport(
                    stamp=stamp, steering_tire_angle=state.steering_tire_angle_rad
                ),
            ),
            (
                config.speed_topic,
                msg.Float64,
                lambda state, stamp: msg.Float64(data=state.speed_mps),
            ),
            (
                config.clock_topic,
                msg.Clock,
                lambda state, stamp: msg.Clock(clock=stamp),
            ),
            (
                config.turn_indicators_report_topic,
                msg.TurnIndicatorsReport,
                lambda state, stamp: msg.TurnIndicatorsReport(
                    stamp=stamp, report=state.turn_indicators
                ),
            ),
        )
        published = [(name, t, build) for name, t, build in state_topics if name]
        publishers: List[Tuple[DataWriter, _Build]] = [
            (
                DataWriter(
                    participant,
                    Topic(participant, msg.dds_topic(name), message_type),
                    qos=_qos(1),
                ),
                build,
            )
            for name, message_type, build in published
        ]
        # Reliable, as every other topic here: it matches a best-effort
        # subscriber (ROS 2's sensor-data profile) as well as a reliable one.
        image_writers = [
            DataWriter(
                participant,
                Topic(participant, msg.dds_topic(camera.topic), msg.Image),
                qos=_qos(1),
            )
            for camera in config.cameras
        ]
        drains = [
            (source.name, _source_drain(participant, source))
            for source in config.sources
        ]
        turn_indicators = (
            _reader(
                participant,
                config.turn_indicators_command_topic,
                msg.TurnIndicatorsCommand,
                1,
            )
            if config.turn_indicators_command_topic
            else None
        )
        self._publishers = publishers
        self._image_writers = image_writers
        self._drains = drains
        self._turn_indicators = turn_indicators
        logger.info(
            "Joined DDS domain %d: publishing %s; commands from %s%s",
            config.domain_id,
            ", ".join(
                [name for name, _, _ in published]
                + [camera.topic for camera in config.cameras]
            )
            or "nothing",
            ", ".join(
                f"{source.name} ({source.kind}: {', '.join(source.topics)})"
                for source in config.sources
            ),
            (
                f"; turn indicators from {config.turn_indicators_command_topic}"
                if config.turn_indicators_command_topic
                else ""
            ),
        )

    def publish_state(self, state: EgoState) -> None:
        stamp = ros_time(state.stamp_us)
        for writer, build in self._publishers:
            writer.write(build(state, stamp))

    def publish_image(self, frame: CameraFrame) -> None:
        camera = self._config.cameras[frame.camera]
        self._image_writers[frame.camera].write(
            msg.Image(
                header=msg.Header(
                    stamp=ros_time(frame.stamp_us), frame_id=camera.header_frame_id
                ),
                height=frame.height,
                width=frame.width,
                encoding="bgra8",
                step=frame.width * 4,
                # Image.serialize writes bytes as one block.
                data=cast(Any, frame.bgra),
            )
        )

    def poll(self) -> List[Received]:
        return [(name, command) for name, drain in self._drains for command in drain()]

    def poll_turn_indicators(self) -> Optional[int]:
        if self._turn_indicators is None:
            return None
        samples = _take(self._turn_indicators, 1)
        return int(samples[-1].command) if samples else None

    def close(self) -> None:
        # Dropping the participant deletes every entity it owns.
        self._drains = []
        self._turn_indicators = None
        self._publishers = []
        self._image_writers = []
        self._participant = None
