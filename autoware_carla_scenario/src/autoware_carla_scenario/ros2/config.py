"""Settings for the ego entity that talks to ROS 2 nodes over DDS.

:class:`Ros2EgoConfig` says what the entity publishes about the ego and which
topics it takes commands from; :class:`CommandSourceConfig` is one of those
command sources.  Neither imports a DDS implementation, so a config can be built
and validated where none is installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple

from ..constants import MAX_ROS_DOMAIN_ID, US_PER_S
from ..seed import check_whole_number
from ..sensor.base import check_camera_settings
from ..sensor.carla_camera import CarlaCameraSensorConfig, warn_of_frame_rate

__all__ = [
    "COMMAND_KINDS",
    "FLOAT32_MAX",
    "ON_STALE_ACTIONS",
    "CommandSourceConfig",
    "Ros2CameraConfig",
    "Ros2EgoConfig",
]

#: What a command source carries:
#:
#: * ``"trajectory"`` -- ``autoware_planning_msgs/msg/Trajectory`` on
#:   :attr:`CommandSourceConfig.topic`, tracked by the framework's own
#:   trajectory follower.
#: * ``"steer_accel"`` -- two ``std_msgs/msg/Float64`` topics, a steering angle
#:   and an acceleration, as VisionPilot publishes them; handed to CARLA's
#:   Ackermann controller.
#: * ``"control"`` -- ``autoware_control_msgs/msg/Control`` on
#:   :attr:`CommandSourceConfig.topic`; handed to CARLA's Ackermann controller.
COMMAND_KINDS: Tuple[str, ...] = ("trajectory", "steer_accel", "control")

#: What the entity does once every source has gone stale:
#:
#: * ``"hold"`` -- keep applying the last command, as a ROS 2 node that relays
#:   commands to CARLA does when its upstream stops.
#: * ``"brake"`` -- brake to a stop.
ON_STALE_ACTIONS: Tuple[str, ...] = ("hold", "brake")

#: The largest finite float32.  ``carla.VehicleAckermannControl`` holds each of
#: its fields as a float32, and a larger value becomes an infinity there
#: (#2505): every number the entity hands CARLA's Ackermann controller is at most
#: this in magnitude.
FLOAT32_MAX: float = 3.4028234663852886e38

#: Nanoseconds per second: the transport pairs the halves of a
#: ``steer_accel`` source within ``pair_window_s`` in nanoseconds.
_NS_PER_S: int = 1_000_000_000


# A mapping (a Hydra node) is not coerced: a field annotated float may hold a
# quoted "0.3" or a bool, which math.isfinite() would refuse with a TypeError
# naming no key, or take as 1.0 and 0.0.


def _check_number(owner: str, key: str, value: float) -> None:
    """Refuse *value* unless it is an int or a float, not a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{owner}: {key} must be a number, got {value!r}")


def _finite(value: float, scale: float = 1.0) -> bool:
    """Whether *value* times *scale* is finite, as a float.  False for an int
    no float can hold (``10**400``), which ``float()`` refuses with an
    ``OverflowError`` naming no key (#3005)."""
    try:
        return math.isfinite(float(value) * scale)
    except OverflowError:
        return False


def _whole_number(owner: str, key: str, value: int) -> int:
    """*value* as an int, refused unless a whole number: ``7`` or ``7.0``, not
    ``7.5``, a bool or a string
    (:func:`~autoware_carla_scenario.seed.check_whole_number`)."""
    return check_whole_number(f"{owner}: {key}", value)


#: The characters of a topic name: ROS 2's, less ``~`` and ``{}``.
_TOPIC_NAME_CHARACTERS: str = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_/"
)


def _topic_name_problem(name: str) -> str:
    """Why *name* is not a topic name the entity can use; ``""`` if it is one.

    The ROS 2 name rules, less what a node expands: a name is absolute
    (``/vehicle/speed``) or relative (``vehicle/speed``, which the entity, in
    no namespace, takes as ``/vehicle/speed``), made of ``A-Z``, ``a-z``,
    ``0-9``, ``_`` and ``/``, with no empty token (``//``), no trailing ``/``
    (so not ``/`` alone) and no token that starts with a digit.  A private
    name (``~``) and a substitution (``{node}``) are refused: a ROS 2 node
    expands them, and the entity is not one.  Cyclone itself refuses some of
    these names (a space, a ``*``), but only as the entity joins the domain,
    once the ego has spawned (#1870).
    """
    if not name:
        return "it is empty"
    for character in name:
        if character == "~" or character == "{" or character == "}":
            return (
                "a private name (~) or a substitution ({...}) is expanded by a "
                "ROS 2 node, which this entity is not: give the name in full"
            )
        if character not in _TOPIC_NAME_CHARACTERS:
            return f"{character!r} is none of A-Z, a-z, 0-9, _ and /"
    if "//" in name:
        return "it holds an empty token (//)"
    if name.endswith("/"):
        return "it ends with /"
    for token in name.split("/"):
        if token and token[0] in "0123456789":
            return f"its token {token!r} starts with a digit"
    return ""


def _absolute_topic(name: str) -> str:
    """*name* as the entity names it on DDS: a relative name is taken from the
    root namespace, so ``vehicle/speed`` is ``/vehicle/speed``
    (:func:`~.messages.dds_topic` maps both to one DDS topic)."""
    return "/" + name.lstrip("/")


def _check_topic(key: str, name: str) -> None:
    """Refuse *name* unless it is a ROS 2 topic name (:func:`_topic_name_problem`);
    the error names *key*, as the ``domain_id`` check does."""
    if not isinstance(name, str):
        raise ValueError(f"{key} must be a ROS 2 topic name, got {name!r}")
    problem = _topic_name_problem(name)
    if problem:
        raise ValueError(f"{key} must be a ROS 2 topic name, got {name!r}: {problem}")


@dataclass(frozen=True)
class CommandSourceConfig:
    """One ROS 2 publisher the ego takes commands from.

    Sources are arbitrated every tick: of those whose last command arrived at
    most :attr:`stale_s` ago, the one with the highest :attr:`priority` drives.

    Attributes:
        name: The source's name in logs and :attr:`Ros2EgoEntity.active_source`.
        kind: One of :data:`COMMAND_KINDS`.
        topic: The command topic, for ``trajectory`` and ``control``.
        steering_topic: The steering topic, for ``steer_accel``.
        acceleration_topic: The acceleration topic, for ``steer_accel``; not
            the steering topic.
        priority: Higher wins among the fresh sources.  A whole number
            (``10``, or ``10.0`` kept as ``10``; not a bool, ``10.5`` or a
            string).
        stale_s: Simulated seconds after its last command that a source stops
            counting as fresh.
        steering_sign: Multiplies a ``steer_accel`` steering angle into UE
            CARLA's Ackermann steer, positive to the right (negated for
            mini-carla's, positive to the left).
            VisionPilot already steers positive to the right, so ``1.0``.  Not
            zero, which would pin the steering straight; a negative value
            flips the sign.
        speed_horizon_s: A ``steer_accel`` acceleration becomes the Ackermann
            target speed ``speed + acceleration * speed_horizon_s``, as
            VisionPilot's ``carla_control_publisher`` builds it.  Positive: zero
            would pin the target to the current speed, and a negative horizon
            would turn a request to accelerate into braking.
        jerk_mps3: The jerk handed to CARLA's Ackermann controller, for
            ``steer_accel`` and for a ``control`` command that leaves its jerk
            undefined.  CARLA's controller does not use it (it stores the
            magnitude and never reads it again), so it has no effect on the
            vehicle; it is kept for compatibility (#2505).  Not negative and at
            most :data:`FLOAT32_MAX`; ``0`` is allowed, the jerk
            ``carla.VehicleAckermannControl`` takes by default.
        pair_window_s: For ``steer_accel``, how far apart (in the publisher's
            clock, by the samples' DDS source timestamps) the steering and the
            acceleration of one cycle may be written.  A half with no partner
            that close is dropped (:class:`~.commands.SteerAccelPairer`).
            ``None`` takes half the publisher's cycle, measured from the
            timestamps, which suits any publisher that writes the two halves
            of a cycle closer to each other than to the next cycle's.  When
            set, positive and finite.
    """

    name: str
    kind: str
    topic: str = ""
    steering_topic: str = ""
    acceleration_topic: str = ""
    priority: int = 0
    stale_s: float = 0.3
    steering_sign: float = 1.0
    speed_horizon_s: float = 2.0
    jerk_mps3: float = 10.0
    pair_window_s: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ValueError(
                f"command source: name must be a string, got {self.name!r}"
            )
        if not self.name:
            raise ValueError("a command source needs a name")
        if self.kind not in COMMAND_KINDS:
            raise ValueError(
                f"command source {self.name!r}: unknown kind {self.kind!r}, "
                f"expected one of {COMMAND_KINDS}"
            )
        if self.kind == "steer_accel":
            if not self.steering_topic or not self.acceleration_topic:
                raise ValueError(
                    f"command source {self.name!r}: steer_accel needs "
                    "steering_topic and acceleration_topic"
                )
        elif not self.topic:
            raise ValueError(f"command source {self.name!r}: {self.kind} needs a topic")
        owner = f"command source {self.name!r}"
        # Checked here: Cyclone refuses a bad name only as the entity joins
        # the domain, once the scenario has started (#1870).
        for topic_key, topic in (
            ("topic", self.topic),
            ("steering_topic", self.steering_topic),
            ("acceleration_topic", self.acceleration_topic),
        ):
            if topic:
                _check_topic(f"{owner}: {topic_key}", topic)
        # One topic for both halves would pair each sample with itself;
        # compared in absolute form, as `s` and `/s` are one DDS topic.
        if self.kind == "steer_accel" and _absolute_topic(
            self.steering_topic
        ) == _absolute_topic(self.acceleration_topic):
            given = (
                f"{self.steering_topic!r} for both"
                if self.steering_topic == self.acceleration_topic
                else f"{self.steering_topic!r} and {self.acceleration_topic!r}, "
                "the same topic"
            )
            raise ValueError(
                f"command source {self.name!r}: steering_topic and "
                f"acceleration_topic must differ, got {given}"
            )
        # The arbiter compares priorities: a quoted "10" would only fail there,
        # on the first tick two sources are fresh, and a NaN would never win.
        object.__setattr__(
            self, "priority", _whole_number(owner, "priority", self.priority)
        )
        for key, value in (
            ("stale_s", self.stale_s),
            ("steering_sign", self.steering_sign),
            ("speed_horizon_s", self.speed_horizon_s),
            ("jerk_mps3", self.jerk_mps3),
        ):
            _check_number(owner, key, value)
        # A NaN fails every comparison: a NaN stale_s would pass a `<= 0`
        # check and then never count a command fresh, and a NaN gain makes
        # every command non-finite, so the ego brakes for the whole run.
        # stale_s * US_PER_S as a float, not stale_s: a finite value above
        # about 1.8e302 (the float maximum over US_PER_S) overflows to
        # infinity in microseconds, and stale_us would raise OverflowError on
        # the arbiter's first tick.  An int too big for a float (10**400) makes
        # float() raise OverflowError, which _finite takes as not finite.
        if not _finite(self.stale_s, US_PER_S) or self.stale_s <= 0.0:
            raise ValueError(
                f"command source {self.name!r}: stale_s must be positive and "
                f"finite, got {self.stale_s}"
            )
        window = self.pair_window_s
        if window is not None:
            _check_number(owner, "pair_window_s", window)
        # A zero window never pairs two halves written apart, so the source
        # would never drive (#2664).  In nanoseconds, as the transport pairs
        # them: a finite window above about 1.8e299 overflows to infinity
        # there, and opening the transport would raise OverflowError (#3005).
        if window is not None and (not _finite(window, _NS_PER_S) or window <= 0.0):
            raise ValueError(
                f"command source {self.name!r}: pair_window_s must be positive and "
                f"finite, got {window}"
            )
        for key, value in (
            ("steering_sign", self.steering_sign),
            ("speed_horizon_s", self.speed_horizon_s),
            ("jerk_mps3", self.jerk_mps3),
        ):
            if not _finite(value):
                raise ValueError(
                    f"command source {self.name!r}: {key} must be finite, got {value}"
                )
        # Each is finite here, so a comparison means what it says.
        if self.steering_sign == 0.0:
            raise ValueError(
                f"command source {self.name!r}: steering_sign must not be zero, "
                f"got {self.steering_sign}"
            )
        if self.speed_horizon_s <= 0.0:
            raise ValueError(
                f"command source {self.name!r}: speed_horizon_s must be positive, "
                f"got {self.speed_horizon_s}"
            )
        if self.jerk_mps3 < 0.0:
            raise ValueError(
                f"command source {self.name!r}: jerk_mps3 must not be negative, "
                f"got {self.jerk_mps3}"
            )
        # Handed to CARLA as a float32: a larger one would reach it as an
        # infinity, and the entity would brake on every command it fills in.
        if self.jerk_mps3 > FLOAT32_MAX:
            raise ValueError(
                f"command source {self.name!r}: jerk_mps3 must be at most "
                f"{FLOAT32_MAX!r} (float32's range), got {self.jerk_mps3}"
            )

    @property
    def topics(self) -> Tuple[str, ...]:
        """Every topic this source reads."""
        if self.kind == "steer_accel":
            return tuple([self.steering_topic, self.acceleration_topic])
        return tuple([self.topic])

    @property
    def stale_us(self) -> int:
        """:attr:`stale_s` in microseconds, the clock commands are timed on."""
        return int(round(self.stale_s * US_PER_S))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "CommandSourceConfig":
        """Build from a plain mapping (e.g. a Hydra node).

        A null setting is its default, as an absent one; an ``Optional``
        one (``pair_window_s``) keeps null as its value.

        Raises:
            ValueError: If *mapping* holds a key this config does not define,
                or leaves ``name`` or ``kind``, which have no default, absent
                or null.
        """
        from ..utils.config import checked_options, null_as_default  # noqa: PLC0415

        checked = checked_options(cls, mapping)
        # Absent or null, a required key would leave the constructor to raise
        # a TypeError, which the pre-run checks do not catch (#2261).
        for key in ("name", "kind"):
            if checked.get(key) is None:
                raise ValueError(f"command source: {key} is required, got None")
        return cls(**null_as_default(cls, checked))


@dataclass(frozen=True)
class Ros2CameraConfig:
    """A camera on the ego whose frames the entity publishes itself.

    For a CARLA server built without ROS 2, which publishes no camera of its
    own.  Each frame goes out as a ``sensor_msgs/msg/Image`` in ``bgra8``, stamped
    with its simulation time, as CARLA's own ROS 2 interface publishes it.  The
    rendering and mount fields are a driver camera's
    (:class:`~..driver.base.DriverCameraConfig`): CARLA's convention, x forward,
    y right, z up, degrees.

    Attributes:
        topic: The image topic.  CARLA's own interface names it
            ``/carla/<role name>/<sensor ros_name>/image``.
        frame_id: ``header.frame_id`` of the published images, a string; the
            :attr:`logical_id` when empty.
        logical_id: The camera's name in logs; a non-empty string.

    Raises:
        ValueError: If the logical_id is not a non-empty string, the frame_id
            not a string, the topic not a ROS 2 topic name, the image size
            is not a positive whole number (``960``, or ``960.0`` kept as the
            int ``960``; not ``960.5``, a bool or a string), the fps is not
            positive and finite, the ``fov`` is outside (0, 180) degrees, or
            the mount is not finite.
    """

    topic: str = ""
    frame_id: str = ""
    logical_id: str = "camera"
    image_width: int = 960
    image_height: int = 604
    fov: float = 120.0
    fps: float = 20.0
    position_x: float = 1.5
    position_y: float = 0.0
    position_z: float = 1.6
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def __post_init__(self) -> None:
        # The camera's name heads every message below, and is the images'
        # frame when frame_id is empty: "" would publish no frame (#2261).
        if not isinstance(self.logical_id, str) or not self.logical_id:
            raise ValueError(
                f"camera: logical_id must be a non-empty string, got {self.logical_id!r}"
            )
        # Empty is the logical_id; false would be read as empty too, and a
        # number would fail only in the sensor thread, once the ego has spawned.
        if not isinstance(self.frame_id, str):
            raise ValueError(
                f"camera {self.logical_id!r}: frame_id must be a string, "
                f"got {self.frame_id!r}"
            )
        if not self.topic:
            raise ValueError(f"camera {self.logical_id!r} needs a topic")
        owner = f"camera {self.logical_id!r}"
        _check_topic(f"{owner}: topic", self.topic)
        # As a driver camera's (DriverCameraConfig), the sensor config's
        # checks (check_camera_settings, #2766): the size a whole number,
        # kept as an int, so CARLA is handed "960", never "960.0" (#1472); a
        # bad size, fps or fov would only fail as the camera attaches, after
        # the ego has spawned (#1399).
        width, height = check_camera_settings(
            owner,
            self.image_width,
            self.image_height,
            self.fov,
            self.fps,
            self.position_x,
            self.position_y,
            self.position_z,
            self.roll,
            self.pitch,
            self.yaw,
        )
        object.__setattr__(self, "image_width", width)
        object.__setattr__(self, "image_height", height)
        # A rate off the tick runs, as it always has, but not at that rate.
        warn_of_frame_rate(owner, self.fps)

    @property
    def header_frame_id(self) -> str:
        """The ``header.frame_id`` its images carry."""
        return self.frame_id if self.frame_id else self.logical_id

    def to_sensor_config(self) -> CarlaCameraSensorConfig:
        """The CARLA sensor configuration of this camera."""
        return CarlaCameraSensorConfig(
            image_width=self.image_width,
            image_height=self.image_height,
            fov=self.fov,
            fps=self.fps,
            position_x=self.position_x,
            position_y=self.position_y,
            position_z=self.position_z,
            roll=self.roll,
            pitch=self.pitch,
            yaw=self.yaw,
        )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "Ros2CameraConfig":
        """Build from a plain mapping (e.g. a Hydra node).

        A null setting is its default, as an absent one.

        Raises:
            ValueError: If *mapping* holds a key this config does not define.
        """
        from ..utils.config import checked_options, null_as_default  # noqa: PLC0415

        return cls(**null_as_default(cls, checked_options(cls, mapping)))


def _no_cameras() -> Tuple[Ros2CameraConfig, ...]:
    cameras: List[Ros2CameraConfig] = []
    return tuple(cameras)


def _default_sources() -> Tuple[CommandSourceConfig, ...]:
    return tuple(
        [
            CommandSourceConfig(
                name="planner",
                kind="trajectory",
                topic="/planning/scenario_planning/trajectory",
            )
        ]
    )


@dataclass(frozen=True)
class Ros2EgoConfig:
    """How the ego meets ROS 2 nodes over DDS.

    Topics are ROS 2 names (``/vehicle/speed``), checked as the config is
    built (absolute or relative, ``A-Z``, ``a-z``, ``0-9``, ``_`` and ``/``; no
    ``//``, trailing ``/``, token starting with a digit, ``~`` or ``{}``);
    ``None`` leaves that one unpublished (not ``False`` or ``""``, which are
    refused).  Every topic the entity reads or writes is compared in absolute
    form (``vehicle/speed`` is ``/vehicle/speed``): a topic it reads may not be
    one it publishes, and one topic may not carry two message types (#2758).
    Poses are published in the right-handed local frame -- CARLA's
    world with ``y`` flipped, as CARLA's own ROS 2 interface publishes it -- with
    the origin on the rear axle, Autoware's ``base_link``.

    Attributes:
        domain_id: The DDS domain (``ROS_DOMAIN_ID``): a whole number (``7``,
            or ``7.0`` kept as ``7``; not a bool or a string) from 0 to
            :data:`~autoware_carla_scenario.constants.MAX_ROS_DOMAIN_ID`
            (232), the domains ROS 2 can use.
        frame_id: ``header.frame_id`` of the published odometry; a non-empty
            string.
        child_frame_id: Its ``child_frame_id``; a non-empty string.
        kinematic_state_topic: ``nav_msgs/msg/Odometry`` of the ego.
        steering_status_topic: ``autoware_vehicle_msgs/msg/SteeringReport``.
        speed_topic: ``std_msgs/msg/Float64``, the ground speed in m/s.
        clock_topic: ``rosgraph_msgs/msg/Clock``, for a CARLA server built
            without ROS 2, whose own ``/clock`` is then missing.
        turn_indicators_command_topic: ``autoware_vehicle_msgs/msg/TurnIndicatorsCommand``
            the ego's turn indicators are lit from, whichever source drives;
            ``None`` leaves them to the scenario.
        turn_indicators_report_topic: ``autoware_vehicle_msgs/msg/TurnIndicatorsReport``
            of the indicators the ego shows, as a vehicle interface reports them.
        rear_axle_offset_m: Offset from the actor origin back to ``base_link``;
            ``None`` derives it from the wheels, else the box.
        on_stale: One of :data:`ON_STALE_ACTIONS`.
        sources: The command sources, see :class:`CommandSourceConfig`.
        cameras: Cameras whose frames the entity publishes, for a CARLA server
            built without ROS 2; see :class:`Ros2CameraConfig`.
    """

    domain_id: int = 0
    frame_id: str = "map"
    child_frame_id: str = "base_link"
    kinematic_state_topic: Optional[str] = "/localization/kinematic_state"
    steering_status_topic: Optional[str] = "/vehicle/status/steering_status"
    speed_topic: Optional[str] = "/vehicle/speed"
    clock_topic: Optional[str] = None
    turn_indicators_command_topic: Optional[str] = (
        "/control/command/turn_indicators_cmd"
    )
    turn_indicators_report_topic: Optional[str] = (
        "/vehicle/status/turn_indicators_status"
    )
    rear_axle_offset_m: Optional[float] = None
    on_stale: str = "hold"
    sources: Tuple[CommandSourceConfig, ...] = field(default_factory=_default_sources)
    cameras: Tuple[Ros2CameraConfig, ...] = field(default_factory=_no_cameras)

    def __post_init__(self) -> None:
        # Checked here: the domain is first used as the entity joins it, once
        # the scenario has started and the ego has spawned, where 233 fails
        # with an opaque DDSException and "7" with a ctypes TypeError.
        # Kept as an int, as the DDS bindings take it.
        try:
            domain_id = check_whole_number("domain_id", self.domain_id)
        except ValueError:
            domain_id = -1
        if not 0 <= domain_id <= MAX_ROS_DOMAIN_ID:
            raise ValueError(
                "domain_id must be a ROS domain id, a whole number from 0 to "
                f"{MAX_ROS_DOMAIN_ID}, got {self.domain_id!r}"
            )
        object.__setattr__(self, "domain_id", domain_id)
        # The odometry's frames: None would fail only at the first publish,
        # once the ego has spawned, and "" names no frame.
        for key, frame in (
            ("frame_id", self.frame_id),
            ("child_frame_id", self.child_frame_id),
        ):
            if not isinstance(frame, str) or not frame:
                raise ValueError(f"{key} must be a frame name, got {frame!r}")
        # None leaves a topic unpublished, or unread; false, 0 or "" is
        # refused rather than read as None too (#2217).
        for key, topic in (
            ("kinematic_state_topic", self.kinematic_state_topic),
            ("steering_status_topic", self.steering_status_topic),
            ("speed_topic", self.speed_topic),
            ("clock_topic", self.clock_topic),
            ("turn_indicators_command_topic", self.turn_indicators_command_topic),
            ("turn_indicators_report_topic", self.turn_indicators_report_topic),
        ):
            if topic is not None:
                _check_topic(key, topic)
        if self.on_stale not in ON_STALE_ACTIONS:
            raise ValueError(
                f"unknown on_stale {self.on_stale!r}, expected one of "
                f"{ON_STALE_ACTIONS}"
            )
        if not self.sources:
            raise ValueError("the ego needs at least one command source")
        offset = self.rear_axle_offset_m
        if offset is not None and (
            isinstance(offset, bool) or not isinstance(offset, (int, float))
        ):
            raise ValueError(f"rear_axle_offset_m must be a number, got {offset!r}")
        if offset is not None and not _finite(offset):
            raise ValueError(f"rear_axle_offset_m must be finite, got {offset}")
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError(f"command source names must be unique, got {names}")
        # Compared as the entity names them: a relative name is taken as
        # absolute, so `cam/image` is `/cam/image`, one DDS topic
        # (messages.dds_topic) the two cameras' frames would interleave on.
        topics = [camera.topic for camera in self.cameras]
        seen: dict[str, str] = {}
        for topic in topics:
            absolute = "/" + topic.lstrip("/")
            if absolute in seen:
                if seen[absolute] == topic:
                    raise ValueError(f"camera topics must be unique, got {topics}")
                raise ValueError(
                    f"camera topics must be unique, got {topics}: "
                    f"{seen[absolute]!r} and {topic!r} are the same topic"
                )
            seen[absolute] = topic
        # Two cameras whose images carry one frame id would give it two
        # mounts (#2829): compared as published, the frame_id or else the
        # logical id.
        frame_ids = [camera.header_frame_id for camera in self.cameras]
        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError(f"camera frame ids must be unique, got {frame_ids}")
        self._check_topic_roles()

    def _check_topic_roles(self) -> None:
        """Refuse a topic the entity reads that it also publishes, and a topic
        used with two message types (#2758).

        Every topic is compared in absolute form, as the entity names it on
        DDS (:func:`_absolute_topic`).  Reading a published topic would take
        the ego's own messages for commands (``steering_topic`` equal to
        ``speed_topic``, both Float64, reads the ego's speed back as a
        steering angle); one topic with two types never delivers.  Two
        sources may read one topic of one type.
        """
        # (setting, topic as given, message type, whether the entity reads it)
        roles: List[Tuple[str, str, str, bool]] = []
        for key, topic, message_type in (
            ("kinematic_state_topic", self.kinematic_state_topic, "nav_msgs/Odometry"),
            (
                "steering_status_topic",
                self.steering_status_topic,
                "autoware_vehicle_msgs/SteeringReport",
            ),
            ("speed_topic", self.speed_topic, "std_msgs/Float64"),
            ("clock_topic", self.clock_topic, "rosgraph_msgs/Clock"),
            (
                "turn_indicators_report_topic",
                self.turn_indicators_report_topic,
                "autoware_vehicle_msgs/TurnIndicatorsReport",
            ),
        ):
            if topic is not None:
                published: str = topic
                roles.append((key, published, message_type, False))
        for camera in self.cameras:
            roles.append(
                (
                    f"camera {camera.logical_id!r}: topic",
                    camera.topic,
                    "sensor_msgs/Image",
                    False,
                )
            )
        command = self.turn_indicators_command_topic
        if command is not None:
            command_topic: str = command
            roles.append(
                (
                    "turn_indicators_command_topic",
                    command_topic,
                    "autoware_vehicle_msgs/TurnIndicatorsCommand",
                    True,
                )
            )
        for source in self.sources:
            owner = f"command source {source.name!r}"
            if source.kind == "steer_accel":
                roles.append(
                    (
                        f"{owner}: steering_topic",
                        source.steering_topic,
                        "std_msgs/Float64",
                        True,
                    )
                )
                roles.append(
                    (
                        f"{owner}: acceleration_topic",
                        source.acceleration_topic,
                        "std_msgs/Float64",
                        True,
                    )
                )
            elif source.kind == "control":
                roles.append(
                    (
                        f"{owner}: topic",
                        source.topic,
                        "autoware_control_msgs/Control",
                        True,
                    )
                )
            else:
                roles.append(
                    (
                        f"{owner}: topic",
                        source.topic,
                        "autoware_planning_msgs/Trajectory",
                        True,
                    )
                )
        for index in range(len(roles)):
            key, topic, message_type, reads = roles[index]
            for earlier in range(index):
                other_key, other, other_type, other_reads = roles[earlier]
                if _absolute_topic(topic) != _absolute_topic(other):
                    continue
                if message_type != other_type:
                    raise ValueError(
                        f"{other_key} {other!r} and {key} {topic!r} are one topic "
                        f"with two message types ({other_type} and "
                        f"{message_type}): a topic carries one type, so one of "
                        "them would never be delivered"
                    )
                # Every published topic is listed before every read one.
                if reads and not other_reads:
                    raise ValueError(
                        f"{key} {topic!r} is {other_key} {other!r}, a topic the "
                        "entity publishes: it would read its own messages back "
                        "as commands"
                    )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "Ros2EgoConfig":
        """Build from a plain mapping (e.g. a Hydra node).

        A ``control`` entry, if present, is ignored: the trajectory follower is
        configured separately, through
        :meth:`~autoware_carla_scenario.driver.control.ControlConfig.from_mapping`.

        A null setting is its default, as an absent one (``domain_id: null``
        is domain 0, ``sources: null`` the default source), except a topic,
        which null leaves unpublished, and ``rear_axle_offset_m``, which null
        derives from the vehicle.

        Raises:
            ValueError: If *mapping* holds a key this config does not define.
        """
        from ..utils.config import (  # noqa: PLC0415
            checked_mapping_list,
            checked_options,
            null_as_default,
        )

        values = null_as_default(cls, checked_options(cls, mapping, ignore={"control"}))
        # A list of mappings, or null for the default: false or a string
        # would fail iterating, naming no key (#2217).
        for key in ("sources", "cameras"):
            items = values.get(key)
            if items is not None:
                values[key] = checked_mapping_list(key, items)
        sources = values.pop("sources", None)
        if sources is not None:
            values["sources"] = tuple(
                CommandSourceConfig.from_mapping(source) for source in sources
            )
        cameras = values.pop("cameras", None)
        if cameras is not None:
            values["cameras"] = tuple(
                Ros2CameraConfig.from_mapping(camera) for camera in cameras
            )
        return cls(**values)
