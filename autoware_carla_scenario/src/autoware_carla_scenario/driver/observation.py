"""Build driver observations from CARLA state.

CARLA's world is **left-handed** (x=East, y=South, z=Up, yaw clockwise) while the alpasim
contract is **right-handed** (x forward, y left, z up).  Everything that crosses that
boundary goes through this module, using the same convention the rest of this package
already documents in :mod:`autoware_carla_scenario.coordinate.transform`: flip ``y`` and
negate the yaw.

There is a second offset to reconcile: alpasim puts the rig origin at the rear-axle centre
projected to the ground, whereas a CARLA actor's origin sits at the vehicle centre.
:func:`rear_axle_offset` derives that shift, and
:attr:`~autoware_carla_scenario.driver.base.DriverClientConfig.rear_axle_offset_m`
overrides it when the derived value is wrong.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, cast

import numpy as np
import numpy.typing as npt

from ..utils.vehicles import WHEEL_UNIT_SCALES, wheel_unit_scale
from .base import EgoObservation
from .geometry import Pose, Trajectory

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


logger = logging.getLogger(__name__)

__all__ = [
    "AccelerationEstimate",
    "camera_extrinsics_to_rig",
    "EgoBox",
    "ego_box",
    "encode_frame_jpeg",
    "ego_observation",
    "ego_observations",
    "lidar_points_to_rig",
    "rear_axle_offset",
    "RouteLine",
    "route_reference_trajectory",
    "route_waypoints_in_rig",
    "sensor_pose_in_rig",
    "to_local_pose",
    "wheelbase",
    "to_local_pose_3d",
    "to_local_vector",
]

#: Rear-axle offsets outside this magnitude (metres) are considered implausible and are
#: replaced by a bounding-box estimate.  Wheel positions read in the wrong unit land
#: far outside this range.
_MAX_PLAUSIBLE_AXLE_OFFSET_M: float = 5.0

#: How far ahead of the rig (metres) the actor's waypoint may lie and still
#: start the route as it is: closer than this, there is nothing to step back.
_ALREADY_LEVEL_M: float = 1e-3

#: How close (metres) two waypoints reached along different ways must be to
#: be the same lane point.
_SAME_POINT_M: float = 0.25

#: Fallback when a fork in the road offers no continuation within the horizon.
_MIN_ROUTE_POINTS: int = 2

#: How far (metres) from the ego a junction lane may run and still be the one
#: it is driving: about half a lane, and the ego off its centre.
_JUNCTION_LANE_REACH_M: float = 2.5

#: How far (degrees) a junction lane may head from the ego and still be the
#: one it is driving: lanes crossing it, or the way back, are not.
_JUNCTION_LANE_HEADING_DEG: float = 60.0

#: How far (metres) behind where the ego last was on a route line it may be
#: found again: it does not go back along a route, but a step can overshoot.
_ROUTE_LINE_BACK_M: float = 5.0

#: Points of a route line closer than this (metres) are one: where a lanelet
#: ends, the next begins.
_ROUTE_LINE_SAME_M: float = 1e-3

#: How far back from a route line's end (metres) its end's lane point is
#: looked for along it (:meth:`RouteLine.station_of`): the route's is half a
#: metre before it, a few metres at most should CARLA snap it elsewhere.
_ROUTE_LINE_END_REACH_M: float = 10.0

#: Less of the horizon than this (metres) left past a route line's end is
#: none: the line reaches the horizon, and nothing is walked on from its end.
_SEAM_EPS_M: float = 1e-6

#: How far past the horizon (metres) a point of the road ahead may lie and
#: still be sent: the points run out to and including the horizon, every path
#: alike (#3092), and this keeps round-off from dropping the last one.
_HORIZON_EPS_M: float = 1e-6

#: Spacing (metres) of the points a route line is eased off its lanes'
#: centre line at (:meth:`RouteLine.eased_off`).
_ROUTE_LINE_EASE_STEP_M: float = 1.0

#: Spacing (metres) of the points a junction lane is searched at for the ego.
_JUNCTION_LANE_STEP_M: float = 1.0


def to_local_vector(x: float, y: float, z: float) -> npt.NDArray[np.float64]:
    """Return a CARLA world *polar* vector in the right-handed local frame."""
    return np.array([x, -y, z], dtype=np.float64)


def _to_local_axial(x: float, y: float, z: float) -> npt.NDArray[np.float64]:
    """Return a CARLA world *axial* vector (e.g. angular velocity) in the local frame.

    The handedness flip is a reflection, so pseudovectors pick up an extra sign change
    relative to :func:`to_local_vector`.
    """
    return np.array([-x, y, -z], dtype=np.float64)


def to_local_pose(
    transform: "carla.Transform", rear_axle_offset_m: float = 0.0
) -> Pose:
    """Return the right-handed local pose of a CARLA transform.

    Args:
        transform: CARLA actor transform.
        rear_axle_offset_m: Signed offset along the vehicle's forward axis from the
            actor origin to the rig origin.  Negative values move the origin backwards.
    """
    yaw = -math.radians(transform.rotation.yaw)
    pose = Pose.from_xyz_yaw(
        transform.location.x, -transform.location.y, transform.location.z, yaw
    )
    if rear_axle_offset_m == 0.0:
        return pose
    shift = Pose.from_xyz_yaw(rear_axle_offset_m, 0.0, 0.0, 0.0)
    return pose @ shift


def to_local_pose_3d(
    transform: "carla.Transform", rear_axle_offset_m: float = 0.0
) -> Pose:
    """Return the right-handed local pose of a CARLA transform, with its full rotation.

    :func:`to_local_pose` keeps the yaw only (the driver contract's rig sits on the
    ground); this keeps the roll and the pitch too, as a ROS 2 ``base_link`` does.
    CARLA's ``yaw * pitch * roll`` rotation, rebuilt in the right-handed frame, is the
    same rotation with the yaw and pitch negated and the roll kept, as in
    :func:`camera_extrinsics_to_rig`.

    Args:
        transform: CARLA actor transform.
        rear_axle_offset_m: Signed offset along the vehicle's own forward axis (its
            body x, pitched and rolled with it) from the actor origin to the rig
            origin.  Negative values move the origin backwards.
    """
    rotation = camera_extrinsics_to_rig(
        0.0,
        0.0,
        0.0,
        transform.rotation.roll,
        transform.rotation.pitch,
        transform.rotation.yaw,
    )
    pose = Pose(
        np.array(
            [transform.location.x, -transform.location.y, transform.location.z],
            dtype=np.float64,
        ),
        rotation.quat_xyzw,
    )
    if rear_axle_offset_m == 0.0:
        return pose
    shift = Pose.from_xyz_yaw(rear_axle_offset_m, 0.0, 0.0, 0.0)
    return pose @ shift


def camera_extrinsics_to_rig(
    position_x: float,
    position_y: float,
    position_z: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
) -> Pose:
    """Return a camera's ``base_link -> camera`` extrinsics as a rig-frame pose.

    The pose is the camera **body**'s (x along the optical axis, y left, z up), the
    frame a CARLA sensor is mounted in. ``rig_to_camera`` on the wire is the optical
    frame's (``carla_driver_interface.geometry.body_to_optical`` of this pose).

    Camera extrinsics are configured in CARLA's convention (x forward, y right, z
    up, degrees), whereas the rig frame is right-handed (x forward, y left, z
    up).  Crossing that boundary is the same
    ``y`` reflection this module applies elsewhere: the translation's ``y`` flips,
    and CARLA's ``yaw * pitch * roll`` rotation, rebuilt in the right-handed frame,
    is the same rotation with the yaw and pitch angles negated and the roll kept.
    The yaw-only case therefore reduces to the "negate the yaw" rule
    :func:`to_local_pose` already uses.
    """
    rotation = (
        Pose.from_axis_angle(2, -math.radians(yaw_deg))
        @ Pose.from_axis_angle(1, -math.radians(pitch_deg))
        @ Pose.from_axis_angle(0, math.radians(roll_deg))
    )
    position = np.array([position_x, -position_y, position_z], dtype=np.float64)
    return Pose(position, rotation.quat_xyzw)


def sensor_pose_in_rig(
    position_x: float,
    position_y: float,
    position_z: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    rear_axle_offset_m: float,
) -> Pose:
    """Return a sensor mount, relative to the vehicle actor, as a pose in the rig frame.

    :func:`camera_extrinsics_to_rig` reads the mount as if it were relative to the rig
    origin; this also moves it from the actor origin to the rig origin (the rear axle),
    which is what points carried into the rig frame need.
    """
    mount = camera_extrinsics_to_rig(
        position_x, position_y, position_z, roll_deg, pitch_deg, yaw_deg
    )
    return Pose.from_xyz_yaw(-rear_axle_offset_m, 0.0, 0.0, 0.0) @ mount


def lidar_points_to_rig(
    points_xyzi_in_sensor: npt.NDArray[np.float32],
    pose_in_rig: Pose,
) -> npt.NDArray[np.float32]:
    """Return a raw ``sensor.lidar.ray_cast`` buffer as ``[N, 4]`` rig-frame points.

    CARLA reports the points in the sensor's own frame, which is left-handed like the
    rest of CARLA: mirroring y makes them right-handed in the sensor frame, and the
    mount (*pose_in_rig*, from :func:`sensor_pose_in_rig`) then carries them into the
    rig.  Intensity passes through untouched.
    """
    raw = np.asarray(points_xyzi_in_sensor, dtype=np.float32).reshape(-1, 4)
    # The mirror folded into the rotation, and float32 throughout: a sweep is up to
    # ~10^5-10^6 points, and float32 is centimetre-exact at LiDAR range.
    rotation = pose_in_rig.rotation_matrix * np.array([1.0, -1.0, 1.0])
    out = np.empty_like(raw)
    np.matmul(raw[:, :3], rotation.T.astype(np.float32), out=out[:, :3])
    out[:, :3] += pose_in_rig.position.astype(np.float32)
    out[:, 3] = raw[:, 3]
    return out


def rear_axle_offset(actor: "carla.Actor", override: Optional[float] = None) -> float:
    """Return the offset from the actor origin back to the rear axle, in metres.

    Args:
        actor: The vehicle actor.
        override: When not ``None``, returned as-is.

    Returns:
        A negative value (the rear axle is behind the vehicle centre), or ``0.0`` when
        neither the wheel physics nor the bounding box can be read, or the box's
        length is not finite.
    """
    if override is not None:
        return override

    # CARLA versions differ in what physics control exposes, and a vehicle
    # blueprint without wheel data is not an error worth aborting a scenario for.
    try:
        physics = actor.get_physics_control()
        wheels = list(physics.wheels)
    except AttributeError:
        wheels = []
    except RuntimeError:
        wheels = []
    except TypeError:
        wheels = []

    # CARLA 0.9.x names a wheel's position ``position`` and reports it in world
    # coordinates and centimetres; CARLA 1.0 and mini_carla name it ``location``
    # and report it in world coordinates and metres.
    # CARLA 0.10 names it ``location`` and leaves it at zero, which says nothing
    # about where the axle is: the bounding box below is all there is then.
    rear_points = []
    for w in wheels[2:4]:
        point = _wheel_point(w)
        if point is not None:
            rear_points.append(point)
    if (
        len(wheels) >= 4
        and all((point.x, point.y, point.z) != (0.0, 0.0, 0.0) for point in rear_points)
        and len(rear_points) == 2
    ):
        transform = actor.get_transform()
        world = np.array(
            [[point.x, point.y, point.z] for point in rear_points], dtype=np.float64
        )
        # Metres first (CARLA 1.0, mini_carla), then centimetres (CARLA 0.9.x):
        # the first unit every rear wheel's whole position is plausible in. Read
        # in the other unit, a wheel lands tens of metres (or kilometres) off the
        # car on some axis, though its forward offset alone can look right
        # (#3043).
        scale = wheel_unit_scale(
            [(point.x, point.y, point.z) for point in rear_points],
            (transform.location.x, transform.location.y, transform.location.z),
            transform.rotation.yaw,
            _half_width(actor),
        )
        # Without a unit, the warning gives the centimetre reading, as before.
        unit = WHEEL_UNIT_SCALES[-1]
        if scale is not None:
            unit = scale
        offset = _axle_offset(transform, world * unit)
        if scale is not None and abs(offset) <= _MAX_PLAUSIBLE_AXLE_OFFSET_M:
            return offset
        logger.warning(
            "Derived rear-axle offset %.2f m is implausible; falling back to the "
            "bounding box. Set driver.rear_axle_offset_m to override.",
            offset,
        )

    try:
        offset = -0.5 * float(actor.bounding_box.extent.x)
    except AttributeError:
        return _no_rear_axle_offset()
    except RuntimeError:
        return _no_rear_axle_offset()
    except TypeError:
        return _no_rear_axle_offset()
    # A box CARLA reports NaN or infinitely long locates no axle, and every
    # consumer (the T4Scene, the T4 dataset's sensor poses, the base_link) would
    # refuse or spread it (#2888).
    if not math.isfinite(offset):
        return _no_rear_axle_offset()
    return offset


@dataclasses.dataclass(frozen=True)
class EgoBox:
    """The ego's bounding box as alpasim's ``VehicleDefinition`` declares it.

    Attributes:
        size_m: The box's full size along its own x, y and z (m): twice CARLA's
            ``extent``.
        rig_to_box: The box centre's pose in the rig (the active
            ``rig -> bounding box`` transform, ``rig_to_bounding_box``).
    """

    size_m: Tuple[float, float, float]
    rig_to_box: Pose


def ego_box(actor: "carla.Actor", rear_axle_offset_m: float) -> Optional[EgoBox]:
    """Return *actor*'s bounding box, its centre placed in the rig.

    CARLA gives the box relative to the actor origin (``bounding_box.location``,
    ``rotation``); the rig origin is *rear_axle_offset_m* along the actor's x from
    it (:func:`rear_axle_offset`), so the centre is moved the way a sensor mount is
    (:func:`sensor_pose_in_rig`).  A policy reads from it where its body is: a
    mini.cooper's centre is 1.58 m ahead of its rear axle.

    Returns:
        ``None`` when the box cannot be read, or is not finite or not a box.
    """
    try:
        box = actor.bounding_box
        extent = [float(box.extent.x), float(box.extent.y), float(box.extent.z)]
        centre = [float(box.location.x), float(box.location.y), float(box.location.z)]
        # mini_carla's box has no rotation: CARLA's is the identity on a vehicle.
        rotation = getattr(box, "rotation", None)
        angles = [
            float(getattr(rotation, name, 0.0)) for name in ("roll", "pitch", "yaw")
        ]
    except AttributeError:
        return None
    except RuntimeError:
        return None
    except TypeError:
        return None
    readings = [*extent, *centre, *angles, rear_axle_offset_m]
    if not all(math.isfinite(value) for value in readings) or min(extent) <= 0.0:
        logger.warning("The ego's bounding box %s is not a box; not declared", extent)
        return None
    return EgoBox(
        size_m=(2.0 * extent[0], 2.0 * extent[1], 2.0 * extent[2]),
        rig_to_box=sensor_pose_in_rig(
            centre[0],
            centre[1],
            centre[2],
            angles[0],
            angles[1],
            angles[2],
            rear_axle_offset_m,
        ),
    )


def _half_width(actor: "carla.Actor") -> float:
    """*actor*'s bounding box half width (m, ``extent.y``), or NaN where it
    cannot be read: :func:`wheel_unit_scale` takes its default then."""
    try:
        return float(actor.bounding_box.extent.y)
    except AttributeError:
        return math.nan
    except RuntimeError:
        return math.nan
    except TypeError:
        return math.nan


def wheelbase(actor: "carla.Actor", physics: Any = None) -> Optional[float]:
    """The distance (m) between a four-wheeled vehicle's front and rear axles,
    from its wheels' positions (read as :func:`rear_axle_offset` reads them),
    or ``None`` where they say nothing (CARLA 0.10's zero locations, no wheel
    physics, an implausible result). *physics*, given, is *actor*'s physics
    control already read."""
    try:
        if physics is None:
            physics = actor.get_physics_control()
        wheels = list(physics.wheels)
    except AttributeError:
        return None
    except RuntimeError:
        return None
    except TypeError:
        return None
    if len(wheels) < 4:
        return None
    points = []
    for w in wheels[:4]:
        point = _wheel_point(w)
        if point is None or (point.x, point.y, point.z) == (0.0, 0.0, 0.0):
            return None
        points.append(point)
    transform = actor.get_transform()
    front = np.array([[p.x, p.y, p.z] for p in points[:2]], dtype=np.float64)
    rear = np.array([[p.x, p.y, p.z] for p in points[2:]], dtype=np.float64)
    # The unit every wheel's whole position is plausible in, as
    # :func:`rear_axle_offset` takes it (#3043).
    scale = wheel_unit_scale(
        [(p.x, p.y, p.z) for p in points],
        (transform.location.x, transform.location.y, transform.location.z),
        transform.rotation.yaw,
        _half_width(actor),
    )
    if scale is None:
        return None
    unit = float(scale)
    ahead = _axle_offset(transform, front * unit)
    behind = _axle_offset(transform, rear * unit)
    if (
        abs(ahead) > _MAX_PLAUSIBLE_AXLE_OFFSET_M
        or abs(behind) > _MAX_PLAUSIBLE_AXLE_OFFSET_M
    ):
        return None
    base = ahead - behind
    return base if base > 0.0 else None


def _axle_offset(
    transform: "carla.Transform",
    world_m: npt.NDArray[np.float64],
) -> float:
    """The mean forward offset (m) from *transform*'s origin of points in world
    metres: an axle's, from its wheels."""
    local = (
        to_local_pose(transform)
        .inverse()
        .transform_points(
            np.stack([to_local_vector(row[0], row[1], row[2]) for row in world_m])
        )
    )
    return float(np.mean(local[:, 0]))


def _wheel_point(wheel: "carla.WheelPhysicsControl") -> "Optional[carla.Location]":
    """A wheel's ``position`` (CARLA 0.9.x) or else its ``location`` (CARLA 1.0,
    0.10 and mini_carla), in world coordinates and whatever unit the server
    reports it in: :func:`rear_axle_offset` tries metres (CARLA 1.0,
    mini_carla), then centimetres (CARLA 0.9.x), and CARLA 0.10's zeros say
    nothing.

    A false position gives way to the location, or to None without one.
    """
    return cast(
        "Optional[carla.Location]",
        getattr(wheel, "position", None) or getattr(wheel, "location", None),
    )


def _no_rear_axle_offset() -> float:
    logger.warning("Could not determine the rear-axle offset; using 0.0")
    return 0.0


def ego_observation(
    actor: "carla.Actor", timestamp_us: int, rear_axle_offset_m: float = 0.0
) -> EgoObservation:
    """Return the ego's pose and dynamic state for one instant.

    The pose is in the local frame; velocities and accelerations are rotated into the
    rig frame, as the contract requires.

    The pose and the linear velocity are both the rig origin's (the rear axle,
    Autoware's ``base_link``).  CARLA reports the actor origin's velocity, so the
    rigid-body lever-arm term is added: ``v_rig = v_origin + w x r`` with ``r`` the
    vector from the actor origin to the rig origin, ``(rear_axle_offset_m, 0, 0)`` in
    the rig frame.  Without it a turning vehicle's rear axle would report a lateral
    velocity of ``yaw_rate * rear_axle_offset_m`` it does not have.  The acceleration
    is the actor origin's as CARLA reports it.

    Args:
        actor: The ego vehicle actor.
        timestamp_us: Simulation time of this observation.
        rear_axle_offset_m: Offset from the actor origin to the rig origin.
    """
    return _observation_at(
        to_local_pose(actor.get_transform(), rear_axle_offset_m),
        actor.get_velocity(),
        actor.get_acceleration(),
        actor.get_angular_velocity(),
        timestamp_us,
        rear_axle_offset_m,
    )


def ego_observations(
    actor: "carla.Actor", timestamp_us: int, rear_axle_offset_m: float = 0.0
) -> Tuple[EgoObservation, EgoObservation]:
    """Return :func:`ego_observation`'s observation and its full-3D counterpart.

    The first is :func:`ego_observation`'s, field for field.  The second is the
    ego's ``base_link`` as ROS 2 has it: the pose with its roll and pitch
    (:func:`to_local_pose_3d`, the rear-axle offset along the vehicle's own,
    pitched, x axis), and the velocities and the acceleration rotated into that
    frame by the full rotation, so on a grade the forward speed is all along
    ``x``.  The actor is read once for both.

    Args:
        actor: The ego vehicle actor.
        timestamp_us: Simulation time of this observation.
        rear_axle_offset_m: Offset from the actor origin to the rig origin.
    """
    transform = actor.get_transform()
    velocity = actor.get_velocity()
    acceleration = actor.get_acceleration()
    angular = actor.get_angular_velocity()
    return (
        _observation_at(
            to_local_pose(transform, rear_axle_offset_m),
            velocity,
            acceleration,
            angular,
            timestamp_us,
            rear_axle_offset_m,
        ),
        _observation_at(
            to_local_pose_3d(transform, rear_axle_offset_m),
            velocity,
            acceleration,
            angular,
            timestamp_us,
            rear_axle_offset_m,
        ),
    )


def _observation_at(
    pose: Pose,
    velocity: "carla.Vector3D",
    acceleration: "carla.Vector3D",
    angular: "carla.Vector3D",
    timestamp_us: int,
    rear_axle_offset_m: float,
) -> EgoObservation:
    """The ego's observation at *pose*, its world vectors rotated into its frame.

    See :func:`ego_observation`.
    """
    rotation = pose.rotation_matrix

    linear_local = to_local_vector(velocity.x, velocity.y, velocity.z)
    accel_local = to_local_vector(acceleration.x, acceleration.y, acceleration.z)
    angular_local = np.radians(_to_local_axial(angular.x, angular.y, angular.z))

    angular_rig = rotation.T @ angular_local
    linear_rig = rotation.T @ linear_local
    if rear_axle_offset_m != 0.0:
        # w x (d, 0, 0) = (0, w_z * d, -w_y * d).
        linear_rig = linear_rig + np.array(
            [
                0.0,
                float(angular_rig[2]) * rear_axle_offset_m,
                -float(angular_rig[1]) * rear_axle_offset_m,
            ],
            dtype=np.float64,
        )

    return EgoObservation(
        timestamp_us=timestamp_us,
        pose=pose,
        linear_velocity=linear_rig,
        angular_velocity=angular_rig,
        linear_acceleration=rotation.T @ accel_local,
        speed_mps=float(np.linalg.norm(linear_rig)),
    )


class AccelerationEstimate:
    """The ego's acceleration as Autoware's localization reports it.

    CARLA's ``get_acceleration`` is the physics step's own: a seam in the road
    reads as -2 to -6 m/s² for a tick.  A policy trained on Autoware's logs has
    seen ``twist2accel``'s instead -- the twist differentiated in the vehicle
    frame and low-passed, ``a = g * a + (1 - g) * dv / dt`` with ``g = 0.9`` on
    a 50 Hz twist -- and it plans the acceleration it is given onward, so a raw
    spike becomes a hard stop.  This applies that filter, its gain rescaled to
    the interval between observations so its time constant stays Autoware's.

    Args:
        gain: ``twist2accel``'s ``accel_lowpass_gain``.
        rate_hz: The rate that gain applies at.
    """

    _gain: float
    _rate_hz: float
    _last: Optional[EgoObservation]
    _acceleration: npt.NDArray[np.float64]

    def __init__(self, gain: float = 0.9, rate_hz: float = 50.0) -> None:
        self._gain = gain
        self._rate_hz = rate_hz
        self.reset()

    def reset(self) -> None:
        """Forget the history: the next observation starts at zero acceleration."""
        self._last = None
        self._acceleration = np.zeros(3)

    def __call__(self, observation: EgoObservation) -> EgoObservation:
        """Return *observation* with its acceleration replaced by the estimate.

        Idempotent per instant: a second observation at the same time gets the
        same estimate.
        """
        last = self._last
        if last is not None and observation.timestamp_us > last.timestamp_us:
            dt_s = (observation.timestamp_us - last.timestamp_us) * 1e-6
            gain = self._gain ** (dt_s * self._rate_hz)
            rate = (observation.linear_velocity - last.linear_velocity) / dt_s
            self._acceleration = gain * self._acceleration + (1.0 - gain) * rate
        if last is None or observation.timestamp_us > last.timestamp_us:
            self._last = observation
        return dataclasses.replace(
            observation, linear_acceleration=self._acceleration.copy()
        )


def encode_frame_jpeg(
    image_bgr: npt.NDArray[np.uint8], quality: int = 90
) -> Optional[bytes]:
    """Return *image_bgr* encoded as JPEG bytes.

    Args:
        image_bgr: ``HxWx3`` BGR array, as produced by
            :meth:`~autoware_carla_scenario.sensor.carla_camera.CarlaCameraSensor.get_image`.
        quality: JPEG quality, 1-100.

    Returns:
        The encoded bytes, or ``None`` if the encoder failed.
    """
    import io  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    buffer = io.BytesIO()
    try:
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1], dtype=np.uint8)
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=int(quality))
    except (OSError, ValueError, TypeError):
        logger.warning("JPEG encoding failed for a %s frame", image_bgr.shape)
        return None
    return buffer.getvalue()


def _leads_onto(
    way: "carla.Waypoint", roads: set[str], step: float, reach_m: float
) -> bool:
    """Whether *way* is on one of *roads*, or a junction's lane onto one.

    A junction's roads overlap and are no route's own
    (:func:`~autoware_carla_scenario.coordinate.route_road_ids`); the road a
    lane through it comes out on says where it goes.
    """
    here = way
    walked = 0.0
    while walked <= reach_m:
        if str(here.road_id) in roads:
            return True
        if not here.is_junction:
            return False
        ahead = here.next(step)
        if not ahead:
            return False
        here = ahead[0]
        walked += step
    return False


def _on_the_route_through_a_junction(
    waypoint: "carla.Waypoint",
    actor: "carla.Actor",
    roads: set[str],
    reach_m: float,
) -> "carla.Waypoint":
    """The point of the junction lane the ego is driving that comes out on one
    of *roads*, in place of *waypoint* when that lane does not.

    In a junction its lanes overlap -- at its mouth the ones straight on, to
    the left and to the right all start at the same point -- and
    ``get_waypoint`` takes the nearest, whichever way it goes: walked from
    there, the road ahead would leave the route the ego was being led along
    and swing to another exit the moment the ego crossed into the junction.
    Of the junction's lanes that come out on *roads*, the one passing nearest
    the ego, within ``_JUNCTION_LANE_REACH_M`` and heading within
    ``_JUNCTION_LANE_HEADING_DEG`` of it, is taken.  *waypoint* is kept when it
    is not in a junction, already leads onto *roads*, or no such lane runs
    there: the ego has left the route, and the road ahead is where it is.
    """
    step = _JUNCTION_LANE_STEP_M
    if not waypoint.is_junction or _leads_onto(waypoint, roads, step, reach_m):
        return waypoint
    try:
        junction = waypoint.get_junction()
        lanes = (
            [] if junction is None else list(junction.get_waypoints(waypoint.lane_type))
        )
    except Exception:  # noqa: BLE001 - a map without its junctions keeps the lane
        logger.debug("Could not read the junction's lanes", exc_info=True)
        return waypoint
    transform = actor.get_transform()
    here = transform.location
    heading = transform.rotation.yaw
    best = waypoint
    best_distance = _JUNCTION_LANE_REACH_M
    for start, _end in lanes:
        if not _leads_onto(start, roads, step, reach_m):
            continue
        point = start
        walked = 0.0
        while point.is_junction and walked <= reach_m:
            location = point.transform.location
            distance = math.hypot(location.x - here.x, location.y - here.y)
            turned = abs(
                (point.transform.rotation.yaw - heading + 180.0) % 360.0 - 180.0
            )
            if distance < best_distance and turned <= _JUNCTION_LANE_HEADING_DEG:
                best, best_distance = point, distance
            ahead = point.next(step)
            if not ahead:
                break
            point = ahead[0]
            walked += step
    return best


def _in_rig(waypoint: "carla.Waypoint", to_rig: Pose) -> npt.NDArray[np.float64]:
    """*waypoint*'s location in the rig frame (*to_rig* maps local into it)."""
    location = waypoint.transform.location
    return to_rig.transform_points(
        np.stack([to_local_vector(location.x, location.y, location.z)])
    )[0]


def _back_to_the_rig(
    waypoint: "carla.Waypoint", ego_pose: Pose
) -> "tuple[carla.Waypoint, float]":
    """The waypoint level with the rig, *waypoint* stepped back along its lane,
    and how far back that is (zero when *waypoint* is kept).

    ``get_waypoint`` is asked for the actor's location, its origin at the
    vehicle centre, while the rig the route is published in is the rear axle,
    ``rear_axle_offset_m`` behind it: walked from there, the route would begin
    that far ahead of the ego.  Stepping back by how far ahead of the rig the
    waypoint lies starts it level with the rig instead.  Of several lanes
    leading in, the one nearest the rig is taken; with none (the start of the
    road network), *waypoint* is kept.
    """
    to_rig = ego_pose.inverse()
    ahead = float(_in_rig(waypoint, to_rig)[0])
    if ahead <= _ALREADY_LEVEL_M:
        return waypoint, 0.0
    behind = list(waypoint.previous(ahead))
    if not behind:
        return waypoint, 0.0
    best = behind[0]
    best_distance_sq = math.inf
    for way in behind:
        point = _in_rig(way, to_rig)
        distance_sq = float(point[0]) ** 2 + float(point[1]) ** 2
        if distance_sq < best_distance_sq:
            best = way
            best_distance_sq = distance_sq
    return best, ahead


def _passes_through(
    way: "carla.Waypoint", lane_point: "carla.Waypoint", past_m: float
) -> bool:
    """Whether *way*, *past_m* along its lane past *lane_point* (behind it when
    negative), is on *lane_point*'s lane: whether stepping back to it lands
    there."""
    if past_m > _ALREADY_LEVEL_M:
        ends = list(way.previous(past_m))
    elif past_m < -_ALREADY_LEVEL_M:
        ends = list(way.next(-past_m))
    else:
        ends = [way]
    target = lane_point.transform.location
    for end in ends:
        location = end.transform.location
        if math.hypot(location.x - target.x, location.y - target.y) < _SAME_POINT_M:
            return True
    return False


class RouteLine:
    """The centre line of a route's lanes, in the local frame, and how far
    along it the ego has come.

    A mission route is fixed: the road ahead the policy is shown runs along
    it, whichever lane the ego is nearest -- through a junction, where the
    lanes straight on, to the left and to the right overlap, or wide of or
    inside a turn -- rather than along the lane CARLA finds the ego on.
    *end* is the lane point at the route's end, from which the road ahead is
    walked on past it; once the ego is past it, from the ego's own place on
    that lane.
    """

    points: List[Tuple[float, float, float]]
    stations: List[float]
    end: "Optional[carla.Waypoint]"
    #: How far along the line the ego was last found.
    progress_m: float
    #: The lane point past the line's end the ego was last level with, from
    #: which the next walk to the ego starts; ``None`` while the ego is on it.
    past_end: "Optional[carla.Waypoint]"

    def __init__(
        self,
        points: List[Tuple[float, float, float]],
        end: "Optional[carla.Waypoint]" = None,
    ) -> None:
        kept: List[Tuple[float, float, float]] = []
        stations: List[float] = []
        for point in points:
            if not kept:
                kept.append(point)
                stations.append(0.0)
                continue
            last = kept[-1]
            step = math.hypot(point[0] - last[0], point[1] - last[1])
            if step > _ROUTE_LINE_SAME_M:
                kept.append(point)
                stations.append(stations[-1] + step)
        self.points = kept
        self.stations = stations
        self.end = end
        self.progress_m = 0.0
        self.past_end = None

    @property
    def length_m(self) -> float:
        return self.stations[-1]

    def cut_at(self, station: float) -> None:
        """End the line *station* along it (``end`` is left as it is)."""
        station = min(max(station, 0.0), self.length_m)
        keep = [
            i for i, s in enumerate(self.stations) if s < station - _ROUTE_LINE_SAME_M
        ]
        cut = self.at(station)
        self.points = [self.points[i] for i in keep] + [cut]
        self.stations = [self.stations[i] for i in keep] + [station]

    def eased_off(self, offset_m: float, lead_in_m: float) -> "RouteLine":
        """A copy of the line that ends *offset_m* to its left (negative: to
        its right), eased over to it along the last *lead_in_m* (all of the
        line, when it is shorter): a place to stop off the lane's centreline
        (``route.ego_stops``' ``offset``).

        The line is unchanged before the lead-in.  Along it the shift rises
        as a half cosine, so the line leaves the centreline and comes to the
        stop running parallel to it, sampled every
        :data:`_ROUTE_LINE_EASE_STEP_M` and at each of the line's own points.
        ``end`` is kept; *offset_m* of zero is the line itself.
        """
        length = self.length_m
        if offset_m == 0.0 or length <= _ROUTE_LINE_SAME_M:
            return self
        start = max(length - max(lead_in_m, 0.0), 0.0)
        span = length - start
        stations = {start, length}
        count = int(span / _ROUTE_LINE_EASE_STEP_M)
        stations.update(start + k * _ROUTE_LINE_EASE_STEP_M for k in range(count + 1))
        stations.update(s for s in self.stations if start < s < length)
        points = [p for p, s in zip(self.points, self.stations) if s < start]
        half = _ROUTE_LINE_EASE_STEP_M / 2
        for station in sorted(stations):
            x, y, z = self.at(station)
            ahead = self.at(min(station + half, length))
            behind = self.at(max(station - half, 0.0))
            dx, dy = ahead[0] - behind[0], ahead[1] - behind[1]
            norm = math.hypot(dx, dy)
            if norm <= 0.0:
                continue
            fraction = 1.0 if span <= 0.0 else (station - start) / span
            shift = offset_m * (0.5 - 0.5 * math.cos(math.pi * fraction))
            # The local frame is right-handed: (-dy, dx) is the line's left.
            points.append((x - dy / norm * shift, y + dx / norm * shift, z))
        return RouteLine(points, self.end)

    def locate(self, x: float, y: float) -> float:
        """How far along the line the point nearest local ``(x, y)`` is, no
        more than ``_ROUTE_LINE_BACK_M`` behind where the ego last was; it is
        where the ego is now."""
        best_distance = math.inf
        best = self.progress_m
        for i in range(len(self.points) - 1):
            x0, y0, _z0 = self.points[i]
            x1, y1, _z1 = self.points[i + 1]
            along = self.stations[i + 1] - self.stations[i]
            fraction = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / (along * along)
            fraction = min(max(fraction, 0.0), 1.0)
            station = self.stations[i] + fraction * along
            if station < self.progress_m - _ROUTE_LINE_BACK_M:
                continue
            distance = math.hypot(
                x0 + fraction * (x1 - x0) - x, y0 + fraction * (y1 - y0) - y
            )
            if distance < best_distance:
                best_distance = distance
                best = station
        self.progress_m = best
        return best

    def station_of(self, x: float, y: float) -> float:
        """How far along the line local ``(x, y)`` lies, read off the segments
        of its last :data:`_ROUTE_LINE_END_REACH_M`: where its end's lane
        point is (which need not be at its end).  Past the line's end it is
        read on along its last segment's direction.  ``progress_m`` is left
        as it is."""
        best_distance = math.inf
        best = self.length_m
        last = len(self.points) - 2
        for i in range(last, -1, -1):
            if self.stations[i + 1] < self.length_m - _ROUTE_LINE_END_REACH_M:
                break
            x0, y0, _z0 = self.points[i]
            x1, y1, _z1 = self.points[i + 1]
            along = self.stations[i + 1] - self.stations[i]
            fraction = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / (along * along)
            fraction = max(fraction, 0.0) if i == last else min(max(fraction, 0.0), 1.0)
            distance = math.hypot(
                x0 + fraction * (x1 - x0) - x, y0 + fraction * (y1 - y0) - y
            )
            if distance < best_distance:
                best_distance = distance
                best = self.stations[i] + fraction * along
        return best

    def at(self, station: float) -> Tuple[float, float, float]:
        """The line's point *station* along it, clamped onto its ends."""
        if station <= 0.0 or len(self.points) == 1:
            return self.points[0]
        for i in range(len(self.points) - 1):
            if station <= self.stations[i + 1]:
                x0, y0, z0 = self.points[i]
                x1, y1, z1 = self.points[i + 1]
                f = (station - self.stations[i]) / (
                    self.stations[i + 1] - self.stations[i]
                )
                return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), z0 + f * (z1 - z0))
        return self.points[-1]

    def between(
        self, from_m: float, to_m: float, step_m: float
    ) -> List[Tuple[float, float, float]]:
        """The line's points every *step_m* from *from_m* out to and including
        *to_m*, as far as it runs.  The stations are counted in whole steps
        from *from_m*, not added up, as the lane walks are (#3092)."""
        points: List[Tuple[float, float, float]] = []
        reach = min(to_m, self.length_m) + _HORIZON_EPS_M
        count = 0
        station = from_m
        while station <= reach:
            points.append(self.at(station))
            count += 1
            station = from_m + count * step_m
        return points


def route_waypoints_in_rig(
    carla_map: "carla.Map",
    actor: "carla.Actor",
    ego_pose: Pose,
    horizon_m: float = 80.0,
    resolution_m: float = 2.0,
    route_roads: Optional[set[str]] = None,
    route_line: Optional[RouteLine] = None,
) -> npt.NDArray[np.float64]:
    """Return the road ahead of *actor* as waypoints in the rig frame.

    With a *route_line* the road ahead is that route's lanes, from level with
    the rig, and past the route's end it is walked on as below: see
    :class:`RouteLine`.

    Walks CARLA's road graph forward from the ego's current waypoint, the lane
    point level with the rig (the rear axle, *ego_pose*'s origin): the first
    waypoint is the rig's projection onto its lane, at rig ``x`` of about zero,
    and the walk covers *horizon_m* from there -- a point every *resolution_m*
    out to and including *horizon_m*, the same count and reach with or without
    a *route_line* (#3092) -- keeping to the actor's lane
    over a fork it passes before reaching the actor.  At a fork further on it
    takes the continuation onto one of *route_roads* -- the OpenDRIVE roads of the
    route the scenario sends the ego along, outside its junctions -- or, into a
    junction, the lane through it that comes out on one; the first one when none
    does, or without a route: a lane-following route without a global planner.
    In a junction, the ego is placed on the lane through it that comes out on
    one of *route_roads* rather than on whichever overlapping lane is nearest.

    Args:
        carla_map: The map to walk.  Pass a cached ``world.get_map()`` -- CARLA rebuilds
            the map object on every call, which is far too costly at policy rate.
        actor: The ego vehicle actor.
        ego_pose: The ego's pose in the local frame, used to convert into the rig frame.
        horizon_m: How far ahead to walk, out to and including it: the last
            point is at *horizon_m* when it is a whole number of steps (and
            the road goes that far), else the last whole step short of it.
        resolution_m: Spacing between waypoints.
        route_roads: The OpenDRIVE road ids (as strings) the route runs on, which
            choose the way at a fork; ``None`` takes the first way.

    Returns:
        An ``(N, 3)`` array in the rig frame.  Empty when the ego is off-road.
    """
    if route_line is not None:
        return _along_the_route_line(
            route_line, ego_pose, horizon_m, resolution_m, route_roads
        )
    waypoint = carla_map.get_waypoint(actor.get_location())
    if waypoint is None:
        logger.warning("Ego is not on a drivable waypoint; sending an empty route")
        return np.zeros((0, 3))
    if route_roads is not None:
        waypoint = _on_the_route_through_a_junction(
            waypoint, actor, route_roads, horizon_m
        )
    on_lane = waypoint
    waypoint, back_m = _back_to_the_rig(waypoint, ego_pose)

    step = max(resolution_m, 0.1)
    points: List[npt.NDArray[np.float64]] = []
    current = waypoint
    travelled = 0.0
    walked = 0
    # Out to and including the horizon, as along a route line (#3092): the
    # distance is counted in whole steps, not added up, so round-off neither
    # drops the last point nor adds one past it.
    while True:
        location = current.transform.location
        points.append(to_local_vector(location.x, location.y, location.z))
        if (walked + 1) * step > horizon_m + _HORIZON_EPS_M:
            break  # the horizon's point is sent: nothing past it is looked at
        following = list(current.next(step))
        if not following:
            break
        if travelled < back_m and len(following) > 1:
            # Stepped back over a fork: the lane the ego is on is the one
            # ``get_waypoint`` found, whatever the route would take.
            past_m = travelled + step - back_m
            on_the_way = [
                way for way in following if _passes_through(way, on_lane, past_m)
            ]
            if on_the_way:
                following = on_the_way
        current = following[0]
        if route_roads is not None and len(following) > 1:
            for way in following:
                if _leads_onto(way, route_roads, step, horizon_m):
                    current = way
                    break
        walked += 1
        travelled = walked * step

    if len(points) < _MIN_ROUTE_POINTS:
        logger.warning("Route walk produced %d point(s) only", len(points))
    if not points:
        return np.zeros((0, 3))
    return ego_pose.inverse().transform_points(np.stack(points))


def _along_the_route_line(
    route_line: RouteLine,
    ego_pose: Pose,
    horizon_m: float,
    resolution_m: float,
    route_roads: Optional[set[str]],
) -> npt.NDArray[np.float64]:
    """:func:`route_waypoints_in_rig` along *route_line*: its points from
    level with the rig out to and including *horizon_m*, walked on from its
    end when it ends sooner.  Once the ego is within a step of its end, or
    past it, the lane is walked on from the ego's own place on it instead
    (:func:`_rolled_on`), so the road ahead still starts at the rig and runs
    *horizon_m*."""
    step = max(resolution_m, 0.1)
    rig = ego_pose.transform_points(np.zeros((1, 3)))[0]
    here = route_line.locate(float(rig[0]), float(rig[1]))
    end = route_line.end
    if end is not None and here >= route_line.length_m - step:
        return _rolled_on(route_line, here, end, ego_pose, horizon_m, step, route_roads)
    route_line.past_end = None
    # A line with nowhere to walk on from ends where it ends (a place to stop,
    # ``route.ego_stops``): at least two points of it are sent, the first
    # behind the rig once the ego is at its end, so the road ahead still has a
    # direction and the policy sees the ego at its end rather than no road.
    if end is None:
        start = min(here, max(route_line.length_m - 2 * step, 0.0))
        points: List[npt.NDArray[np.float64]] = [
            np.array([x, y, z])
            for x, y, z in route_line.between(start, here + horizon_m, step)
        ]
    else:
        points = _line_then_walked_on(
            route_line, here, end, horizon_m, step, route_roads
        )
    if not points:
        return np.zeros((0, 3))
    return ego_pose.inverse().transform_points(np.stack(points))


def _line_then_walked_on(
    route_line: RouteLine,
    here: float,
    end: "carla.Waypoint",
    horizon_m: float,
    step: float,
    route_roads: Optional[set[str]],
) -> List[npt.NDArray[np.float64]]:
    """The road ahead from *here* along *route_line*, in the local frame: the
    line's points every *step* out to and including *horizon_m* past *here*,
    then, where the line ends sooner, the lane walked on from *end* (a lane
    point at or near the line's end) out to the same horizon."""
    points: List[npt.NDArray[np.float64]] = [
        np.array([x, y, z])
        for x, y, z in route_line.between(here, here + horizon_m, step)
    ]
    # Past a line that ends inside the horizon the lane is walked on from its
    # end, the points spaced from the last one sent rather than from the end,
    # so the spacing stays *step* across the seam (#3092).  What is left is
    # counted in whole steps, not from stations, whose round-off would leave
    # a hair over a step multiple and take one step too many.
    last_m = here + step * (len(points) - 1)
    left_m = horizon_m - step * (len(points) - 1)
    if points and route_line.length_m < here + horizon_m and left_m > _SEAM_EPS_M:
        # *end* need not lie at the line's end (the route's is a little before
        # its last lanelet's end): the first point walked is the first
        # station a whole number of steps past the last one sent that is not
        # behind *end*, however far along the line *end* lies.
        location = end.transform.location
        end_x, end_y, _end_z = to_local_vector(location.x, location.y, location.z)
        end_m = route_line.station_of(float(end_x), float(end_y))
        steps = max(1, math.ceil((end_m - last_m) / step - _SEAM_EPS_M))
        points.extend(
            _walked_on(
                end,
                left_m,
                step,
                route_roads,
                first_m=max(last_m + steps * step - end_m, 0.0),
                first_at_m=steps * step,
            )
        )
    return points


def _rolled_on(
    route_line: RouteLine,
    here: float,
    end: "carla.Waypoint",
    ego_pose: Pose,
    horizon_m: float,
    step: float,
    route_roads: Optional[set[str]],
) -> npt.NDArray[np.float64]:
    """The road ahead of an ego at or past *route_line*'s end, in the rig
    frame: the lane on from *end*, walked up to level with the rig, then on for
    *horizon_m* from there, taking the way onto *route_roads* at a fork.
    On the way to the rig a fork takes the branch nearest the rig, as
    :func:`_back_to_the_rig` does: the ego is on it, whatever the route's
    roads, which end before it.  While *end* is still ahead of the rig, the
    road ahead starts at the rig's projection onto the line, *here* along it.

    The walk to the rig starts where the last one stopped
    (``route_line.past_end``), unless the ego has come back behind it.
    """
    to_rig = ego_pose.inverse()
    current = end
    cached = route_line.past_end
    if cached is not None and float(_in_rig(cached, to_rig)[0]) <= _ALREADY_LEVEL_M:
        current = cached
    behind = -float(_in_rig(current, to_rig)[0])
    while behind > step:
        ahead = _nearest_on(current, step, to_rig)
        if ahead is None:
            break
        nearer = -float(_in_rig(ahead, to_rig)[0])
        if nearer >= behind:
            break  # the lane turns away from the ego: it is as near as it gets
        current, behind = ahead, nearer
    route_line.past_end = current
    if behind > _ALREADY_LEVEL_M:
        level = _nearest_on(current, behind, to_rig)
        if level is not None:
            current = level
    if behind < -_ALREADY_LEVEL_M:
        # *current* is still ahead of the rig: the road ahead starts at the
        # rig's projection onto the line, *here* along it, and is walked on
        # from *current* as across the seam -- out to the horizon from the
        # rig, not from *current*, the spacing kept across it (#3092).
        points = _line_then_walked_on(
            route_line, here, current, horizon_m, step, route_roads
        )
        return to_rig.transform_points(np.stack(points))
    location = current.transform.location
    points = [to_local_vector(location.x, location.y, location.z)]
    points.extend(_walked_on(current, horizon_m, step, route_roads))
    return to_rig.transform_points(np.stack(points))


def _nearest_on(
    current: "carla.Waypoint", step: float, to_rig: Pose
) -> "Optional[carla.Waypoint]":
    """The lane point *step* on from *current*, at a fork the branch nearest
    the rig (*to_rig* maps local into the rig frame); ``None`` where the lane
    ends."""
    following = list(current.next(step))
    if not following:
        return None
    best = following[0]
    if len(following) > 1:
        best_distance_sq = math.inf
        for way in following:
            point = _in_rig(way, to_rig)
            distance_sq = float(point[0]) ** 2 + float(point[1]) ** 2
            if distance_sq < best_distance_sq:
                best = way
                best_distance_sq = distance_sq
    return best


def _next_on(
    current: "carla.Waypoint",
    step: float,
    route_roads: Optional[set[str]],
    reach_m: float,
    probe_m: Optional[float] = None,
) -> "Optional[carla.Waypoint]":
    """The lane point *step* on from *current*, the way onto *route_roads* at
    a fork, else the first; ``None`` where the lane ends.  Where a way goes
    is looked at every *probe_m* (*step* by default) along it, not every
    *step*: a short step onto a fork does not make the look short-stepped."""
    following = list(current.next(step))
    if not following:
        return None
    if route_roads is not None and len(following) > 1:
        for way in following:
            if _leads_onto(
                way, route_roads, step if probe_m is None else probe_m, reach_m
            ):
                return way
    return following[0]


def _walked_on(
    start: "carla.Waypoint",
    length_m: float,
    step: float,
    route_roads: Optional[set[str]],
    first_m: Optional[float] = None,
    first_at_m: Optional[float] = None,
) -> List[npt.NDArray[np.float64]]:
    """The road on from *start*, the end of a route line: local-frame points
    every *step* for *length_m* past the last point sent, taking the way onto
    *route_roads* at a fork, else the first.

    The first point is *first_m* past *start* (*start* itself at 0), and
    *first_at_m* past the last point sent; by default both are *step*, the
    last point sent being *start*.  A point *d* past the last point sent is
    walked while ``d <= length_m`` (give or take :data:`_HORIZON_EPS_M`): out
    to and including *length_m*, never past it (#3092)."""
    points: List[npt.NDArray[np.float64]] = []
    current = start
    stride = step if first_m is None else first_m
    first_at = step if first_at_m is None else first_at_m
    # *d* is counted in whole steps from the first point, not added up, so
    # round-off neither drops the last point nor adds one past it.
    walked = 0
    while first_at + walked * step <= length_m + _HORIZON_EPS_M:
        if stride > _SEAM_EPS_M:
            ahead = _next_on(current, stride, route_roads, length_m, probe_m=step)
            if ahead is None:
                break
            current = ahead
        walked += 1
        stride = step
        location = current.transform.location
        points.append(to_local_vector(location.x, location.y, location.z))
    return points


def route_reference_trajectory(
    waypoints_in_rig: npt.NDArray[np.float64],
    start_us: int,
    step_us: int,
) -> Trajectory:
    """Return the route as a timed reference trajectory, for ``GroundTruth``.

    CARLA has no recorded drive to replay, so the route stands in for one: each
    waypoint becomes a pose headed along the path (the last one keeps the heading of
    the segment before it), and consecutive poses are *step_us* apart.

    Args:
        waypoints_in_rig: ``(N, 3)`` route waypoints in the rig frame.
        start_us: Timestamp of the first pose.
        step_us: Time between consecutive poses; must be positive.

    Returns:
        A trajectory in the rig frame, empty when *waypoints_in_rig* is.
    """
    points = np.asarray(waypoints_in_rig, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return Trajectory.empty()
    deltas = np.diff(points[:, :2], axis=0)
    yaws = np.arctan2(deltas[:, 1], deltas[:, 0]) if len(deltas) else np.zeros(1)
    # The last yaw repeated for the last point.
    yaws = np.append(yaws, yaws[-1:])[: len(points)]
    return Trajectory(
        [start_us + index * step_us for index in range(len(points))],
        [
            Pose.from_xyz_yaw(point[0], point[1], point[2], float(yaw))
            for point, yaw in zip(points, yaws)
        ],
    )
