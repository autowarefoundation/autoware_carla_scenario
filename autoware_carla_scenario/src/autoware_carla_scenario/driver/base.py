"""Configuration and the abstract client for an external ego driver.

The scenario framework plays the *runtime* role of the alpasim contract: it owns the
world, renders the observations, and asks a driver policy what to do next.  The policy
runs elsewhere -- typically as a gRPC server built on ``carla-driver-interface``, the
policy-side package (a dependency from PyPI, not part of this repository) -- and this
module defines the seam between the two.

:class:`BaseEgoDriverClient` is deliberately transport-agnostic so tests can substitute a
fake, mirroring how :class:`~autoware_carla_scenario.sensor.base.CameraSensorBase`
abstracts the simulator behind the camera.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import numpy.typing as npt

from ..config_flags import check_flag
from ..constants import FIXED_DELTA_SECONDS, tick_multiple
from ..number_settings import finite_number_setting, number_setting
from ..seed import check_seed, check_whole_number
from ..sensor.base import check_camera_settings
from ..sensor.carla_camera import CarlaCameraSensorConfig, warn_of_frame_rate
from ..sensor.carla_lidar import CarlaLidarSensorConfig
from .actor_visibility import ActorSensorConfig, reported_range_m
from .geometry import Pose, Trajectory
from . import hdmap_files
from .hdmap_files import MAP_FORMATS

if TYPE_CHECKING:
    from t4scene import ControlOutput

    from .observation import EgoBox


__all__ = [
    "DRIVER_TRANSPORTS",
    "BaseEgoDriverClient",
    "DriveOutcome",
    "DriverCameraConfig",
    "DriverCameraLens",
    "DriverClientConfig",
    "DriverLidarConfig",
    "EgoObservation",
]

#: How the run reaches its driver policy (:attr:`DriverClientConfig.transport`).
DRIVER_TRANSPORTS: Tuple[str, ...] = ("tcp", "unix", "direct")

#: Logical camera id used by alpasim's reference rig for the forward-facing camera.
#: Policies look their inputs up by this string, so it must match what the policy expects.
DEFAULT_CAMERA_LOGICAL_ID: str = "camera_front_wide_120fov"

#: Logical id of a driver LiDAR given none (:class:`DriverLidarConfig`).
DEFAULT_LIDAR_LOGICAL_ID: str = "lidar_top"

#: What a drive over gRPC keeps for all but its scene's images: the sweeps (in
#: the renderer data and the scene), the actors, the lights and the route.
_T4_SCENE_REST_BYTES = 16 * 1024 * 1024
#: The time between two rows of a live T4Scene (:attr:`DriverClientConfig.t4_scene`).
T4_SCENE_ROW_S: float = 0.1


def _t4_scene_history_rows(seconds: float) -> int:
    """The rows a T4Scene reaching *seconds* back holds, the current one
    included: *seconds* must be a multiple of :data:`T4_SCENE_ROW_S` (0 is
    the current row alone).

    A value within 1e-9 s of a multiple counts as one (0.3 is not exact in
    binary, and ``0.3 / 0.1`` is 2.9999999999999996), as
    :func:`~autoware_carla_scenario.constants.tick_multiple` counts ticks; a
    large value within a few float steps of one does too (10000000.1 is
    100000000.99999999 rows).  A value between two rows is refused, naming
    the nearest valid ones, not rounded to one of them (#3538).

    Raises:
        ValueError: If *seconds* is negative, not finite, or not a multiple of
            :data:`T4_SCENE_ROW_S`.
    """
    message = (
        f"driver.t4_scene_history_s={seconds} is not a multiple of the "
        f"{T4_SCENE_ROW_S} s between a scene's rows (0.0, 0.1, 0.2, ...)"
    )
    rows = seconds / T4_SCENE_ROW_S
    if not math.isfinite(rows):
        raise ValueError(message)
    whole = round(rows)
    # Compared in rows, with a tolerance that grows with them: 1e-9 s, or
    # a few float steps of the quotient, whichever is larger, so float error
    # in the division never refuses a multiple.
    if whole < 0 or abs(rows - whole) > max(1e-9 / T4_SCENE_ROW_S, abs(rows) * 1e-15):
        if rows >= 0.0:
            below = math.floor(rows)
            # Rounded to the nanosecond: 3 rows are 0.30000000000000004 s.
            low = round(below * T4_SCENE_ROW_S, 9)
            high = round((below + 1) * T4_SCENE_ROW_S, 9)
            message += f"; use {low} or {high}"
        raise ValueError(message)
    return whole + 1


def _number(key: str, value: float) -> float:
    """*value*, a config's float field as it holds it, checked and returned as
    a ``float``.

    A config dataclass is not coerced, so a field typed ``float`` may hold
    whatever its mapping did: Hydra reads ``=true`` as a bool, which
    ``float()`` would take as 1.0, and a quoted ``="0.3"`` as a string, which
    ``math.isfinite()`` would refuse with a ``TypeError`` naming no key
    (#1506).  An int or a float is a number; a bool, a string or anything
    ``float()`` refuses (``None``, a list) is not, and an int too big for a
    float (``10**400``) is refused as not finite: the one check of a number
    setting, :func:`~autoware_carla_scenario.number_settings.number_setting`
    (#2398).

    Raises:
        ValueError: naming *key*.
    """
    return number_setting(key, value)


def _finite_number(key: str, value: float) -> float:
    """*value*, checked as :func:`_number` does, and finite
    (:func:`~autoware_carla_scenario.number_settings.finite_number_setting`).

    Raises:
        ValueError: naming *key*.
    """
    return finite_number_setting(key, value)


def _check_logical_id(kind: str, value: str) -> None:
    """Refuse a sensor's *value* for ``logical_id`` unless a non-empty string.

    The policy addresses the sensor by it: a camera offered under ``None``, a
    number or ``""`` is one the reference policies never find (#2228).

    Raises:
        ValueError: naming *kind* (``camera``, ``LiDAR``) and the value.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{kind} logical_id must be a non-empty string, got {value!r}")


#: The lens models a camera's frames may be drawn through (:class:`DriverCameraLens`).
CAMERA_LENS_MODELS: Tuple[str, ...] = ("ftheta",)

#: Which of an F-theta lens' two polynomials is its definition, the other its inverse.
FTHETA_REFERENCE_POLYS: Tuple[str, ...] = ("pixeldist_to_angle", "angle_to_pixeldist")


@dataclass(frozen=True)
class DriverCameraLens:
    """The lens a camera's frames are drawn through, when they are not CARLA's
    pinhole of the camera's ``fov``: a carla_canvas renderer's own camera, such as
    the Cosmos3 world model's fisheye Hyperion cameras.

    Only NVIDIA's F-theta model, as alpasim's ``FthetaCameraParam`` carries it: a
    ray at angle *theta* from the optical axis lands at the radius
    ``angle_to_pixeldist_poly(theta)`` pixels from the principal point, and
    ``linear_cde`` (``[[c, d], [e, 1]]``) maps that radial offset to pixels.  The
    polynomials' coefficients go up from the constant term; pixels are OpenCV's
    (the centre of the top-left pixel is (0, 0)).

    The policy is sent the lens as it is (:class:`~.egodriver_client.EgoDriverGrpcClient`);
    a T4 dataset, whose cameras are OpenCV's, gets the OpenCV rational model fitted
    to it (:mod:`autoware_carla_scenario.t4`).

    Raises:
        ValueError: If a field is out of its domain.
    """

    model: str = "ftheta"
    #: ``[x, y]`` in pixels.
    principal_point: List[float] = field(default_factory=list)
    #: Radius (pixels) -> angle (radians).
    pixeldist_to_angle_poly: List[float] = field(default_factory=list)
    #: Angle (radians) -> radius (pixels).
    angle_to_pixeldist_poly: List[float] = field(default_factory=list)
    #: The largest angle from the optical axis the lens sees, in radians.
    max_angle: float = 0.0
    #: ``[c, d, e]``.
    linear_cde: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    #: Which polynomial defines the lens (:data:`FTHETA_REFERENCE_POLYS`).
    reference_poly: str = "pixeldist_to_angle"

    def __post_init__(self) -> None:
        # Not coerced: a bool would be read as 1.0 (#1506).  Finite: a NaN or
        # an infinity would reach the policy and the T4 fit (#2277).
        _finite_number("lens.max_angle", self.max_angle)
        for value in self.principal_point:
            _finite_number("lens.principal_point", value)
        for value in self.pixeldist_to_angle_poly:
            _finite_number("lens.pixeldist_to_angle_poly", value)
        for value in self.angle_to_pixeldist_poly:
            _finite_number("lens.angle_to_pixeldist_poly", value)
        for value in self.linear_cde:
            _finite_number("lens.linear_cde", value)
        if self.model not in CAMERA_LENS_MODELS:
            raise ValueError(
                f"lens.model must be one of {CAMERA_LENS_MODELS}, got {self.model!r}"
            )
        if len(self.principal_point) != 2:
            raise ValueError("lens.principal_point must be [x, y]")
        if not self.pixeldist_to_angle_poly or not self.angle_to_pixeldist_poly:
            raise ValueError(
                "lens: an F-theta lens needs both pixeldist_to_angle_poly and "
                "angle_to_pixeldist_poly"
            )
        if not self.max_angle > 0.0:
            raise ValueError("lens.max_angle must be positive (radians)")
        if len(self.linear_cde) != 3:
            raise ValueError("lens.linear_cde must be [c, d, e]")
        # c scales the columns: 0 collapses them (the T4 fit divides by it)
        # and a negative c mirrors them (#2916).
        if not self.linear_cde[0] > 0.0:
            raise ValueError(
                f"lens.linear_cde's c must be positive, got {self.linear_cde[0]}"
            )
        # The focal length, the lens' pixels per radian at its centre: the
        # derivative at 0 of angle_to_pixeldist_poly, its linear coefficient
        # (0 of a constant one).  Not positive, no ray leaves the centre and
        # the T4 fit fails with a LAPACK error naming no key (#2916).
        focal = (
            self.angle_to_pixeldist_poly[1]
            if len(self.angle_to_pixeldist_poly) > 1
            else 0.0
        )
        if not focal > 0.0:
            raise ValueError(
                "lens.angle_to_pixeldist_poly's linear coefficient (the focal "
                f"length, pixels per radian at the centre) must be positive, got {focal}"
            )
        if self.reference_poly not in FTHETA_REFERENCE_POLYS:
            raise ValueError(
                f"lens.reference_poly must be one of {FTHETA_REFERENCE_POLYS}, "
                f"got {self.reference_poly!r}"
            )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "DriverCameraLens":
        """Return a lens built from a plain mapping (e.g. a Hydra node).

        A null setting is its default, as an absent one (``linear_cde: null``
        is ``[1.0, 0.0, 0.0]``; a null ``principal_point`` is refused as an
        absent one is).

        Raises:
            ValueError: If *mapping* holds a key this config does not define,
                a list setting is not a list (a number, a string or a mapping;
                #3844), or a setting is out of its domain.
        """
        from ..utils.config import checked_options as _checked  # noqa: PLC0415
        from ..utils.config import null_as_default  # noqa: PLC0415

        values = null_as_default(cls, _checked(cls, mapping))
        for key in (
            "principal_point",
            "pixeldist_to_angle_poly",
            "angle_to_pixeldist_poly",
            "linear_cde",
        ):
            if key in values:
                raw = values[key]
                # A scalar would fail iterating with a TypeError naming no
                # key, and a string or a mapping be read item by item (#3844).
                if isinstance(raw, (str, bytes, Mapping)) or not isinstance(
                    raw, Sequence
                ):
                    raise ValueError(
                        f"lens.{key} must be a list of numbers, got {raw!r}"
                    )
                # Checked before float(), which would take true as 1.0.
                values[key] = [_number(f"lens.{key}", v) for v in raw]
        return cls(**values)


@dataclass(frozen=True)
class DriverCameraConfig:
    """One camera exposed to the driver policy.

    Pairs the alpasim *logical id* a policy addresses the camera by with the CARLA
    camera parameters used to render it.  Defaults match alpasim's front-wide camera,
    which ``carla-driver-interface``'s reference policies look for.

    Extrinsics are relative to the CARLA actor origin (the vehicle's centre, where
    CARLA attaches the sensor), in CARLA's convention (x forward, y right, z up,
    degrees), as a LiDAR's are.  The policy is told the mount in the rig, whose
    origin is the rear axle (``base_link``): moved by the rear-axle offset
    (:attr:`DriverClientConfig.rear_axle_offset_m`, else derived), the way
    :func:`~autoware_carla_scenario.driver.observation.sensor_pose_in_rig` moves it.

    Raises:
        ValueError: If the image size is not a positive whole number
            (:func:`~autoware_carla_scenario.seed.check_whole_number`: ``960``
            or ``960.0``, kept as the int ``960``; not ``960.5``, a bool or a
            string), a float field is not a number (a bool or a string), the
            fps is not positive and finite, the ``fov`` is outside (0, 180)
            degrees, or the mount is not finite.
    """

    logical_id: str = DEFAULT_CAMERA_LOGICAL_ID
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
    #: The lens the frames are drawn through; ``None`` is CARLA's pinhole of
    #: :attr:`fov`.
    lens: Optional[DriverCameraLens] = None

    def __post_init__(self) -> None:
        # The mapping is not coerced, so an int field may hold a float, a
        # bool or a string.  The size is the egodriver contract's integer
        # ``resolution_w``/``_h``, which refuses any float, even 960.0, only
        # when the session starts, after the ego has spawned (#1472): a whole
        # number is kept as an int, anything else refused here.
        _check_logical_id("camera", self.logical_id)
        owner = f"camera {self.logical_id!r}"
        # A float field may likewise hold a bool, which would be taken as 1.0
        # (fps=true would stream at 1 fps), or a string (#1506); a zero,
        # negative, NaN or infinite fps would only fail (or misbehave) as the
        # camera attaches, after the ego has spawned (#1391).  CARLA renders a
        # pinhole of the horizontal fov, which only spans (0, 180) degrees; a
        # lens camera is still made with it.  The checks are the sensor
        # config's (check_camera_settings, #2766).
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

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any], key: Optional[str] = None
    ) -> "DriverCameraConfig":
        """Return a camera config built from a plain mapping (e.g. a Hydra node).

        A null setting is its default, as an absent one (``logical_id: null``
        is :data:`DEFAULT_CAMERA_LOGICAL_ID`, ``fov: null`` 120 degrees), as
        for a ROS 2 camera; ``lens: null`` is CARLA's pinhole.

        Args:
            mapping: The camera's settings.
            key: Where the entry sits (``driver.cameras[0]``): an error is
                prefixed with it and the camera's logical id.

        Raises:
            ValueError: If *mapping* holds a key this config does not define,
                or a setting out of its domain.
        """
        from ..utils.config import (  # noqa: PLC0415
            checked_options,
            entry_id,
            null_as_default,
        )

        try:
            values = null_as_default(cls, checked_options(cls, mapping))
            lens = values.pop("lens", None)
            if lens is not None:
                values["lens"] = DriverCameraLens.from_mapping(lens)
            return cls(**values)
        except ValueError as error:
            if key is None:
                raise
            raise ValueError(
                f"{key} ({entry_id(mapping, DEFAULT_CAMERA_LOGICAL_ID)!r}): {error}"
            ) from error

    def to_sensor_config(self) -> CarlaCameraSensorConfig:
        """Return the CARLA sensor configuration for this camera."""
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


@dataclass(frozen=True)
class DriverLidarConfig(CarlaLidarSensorConfig):
    """One LiDAR mounted on the ego, its sweeps sent to the policy.

    Sweeps ride in ``CarlaRendererData.lidar``, converted into the rig frame, since
    the egodriver contract has no LiDAR submission RPC.  See
    :class:`~autoware_carla_scenario.sensor.carla_lidar.CarlaLidarSensorConfig` for the
    sensor fields; this adds the logical id a policy addresses the sweep by.
    """

    logical_id: str = DEFAULT_LIDAR_LOGICAL_ID

    def __post_init__(self) -> None:
        _check_logical_id("LiDAR", self.logical_id)
        super().__post_init__()

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any], key: Optional[str] = None
    ) -> "DriverLidarConfig":
        """Return a LiDAR config built from a plain mapping (e.g. a Hydra node).

        A null setting is its default, as an absent one (``logical_id: null``
        is ``lidar_top``, ``range_m: null`` 100 m); ``noise_seed: null`` is
        the run's seed, as it is by default.

        Args:
            mapping: The LiDAR's settings.
            key: Where the entry sits (``driver.lidars[0]``): an error is
                prefixed with it and the LiDAR's logical id.

        Raises:
            ValueError: If *mapping* holds a key this config does not define,
                or a setting out of its domain.
        """
        from ..utils.config import (  # noqa: PLC0415
            checked_options,
            entry_id,
            null_as_default,
        )

        try:
            return cls(**null_as_default(cls, checked_options(cls, mapping)))
        except ValueError as error:
            if key is None:
                raise
            raise ValueError(
                f"{key} ({entry_id(mapping, DEFAULT_LIDAR_LOGICAL_ID)!r}): {error}"
            ) from error


@dataclass(frozen=True)
class DriverClientConfig:
    """Connection and cadence settings for an external driver policy."""

    address: str = "localhost:50051"
    """Where the driver's gRPC server is: ``host:port``, or a Unix socket
    (``unix:///path/policy.sock``, ``unix-abstract:name``) -- the one
    :attr:`transport` ``unix`` takes when :attr:`policy` is unset.  Unused when
    the run serves :attr:`policy` itself."""

    policy: Optional[str] = None
    """A policy to serve from this process instead of dialling :attr:`address`.

    A name the reference policies are registered under (``route_follower``) or
    ``package.module:Class``. Set, the run serves it itself, once -- one command
    starts everything -- where :attr:`transport` says: on a free local port
    (``tcp``), on a Unix socket of its own (``unix``), or behind no socket at all,
    its servicer called directly (``direct``). Unset, the policy is a separate
    process already serving at :attr:`address` (``carla-driver-interface serve``,
    an alpasim driver, ...).
    """

    policy_settings: Optional[str] = None
    """A YAML file of the keyword arguments :attr:`policy` is built with: a
    mapping, passed to ``carla_driver_interface.policies.load_policy`` as is.
    What it may hold is the policy's own (stl_driver's ``config`` is its
    ``STLDriverConfig``, by field). ``None`` builds it with none. Needs
    :attr:`policy`: a policy serving in a process of its own was built there.
    """

    transport: str = "tcp"
    """How the run reaches the policy, one of :data:`DRIVER_TRANSPORTS`.

    * ``tcp`` (the default): dial :attr:`address`; with :attr:`policy`, serve it on
      a free local port and dial that.
    * ``unix``: a Unix domain socket instead of a port. With :attr:`policy`, the
      run serves it on a socket in a directory of its own, so runs sharing a node
      never meet; without, :attr:`address` names the socket another process
      serves (``unix:///run/policy.sock``,
      ``carla-driver-interface serve --host unix:///run/policy.sock``).
    * ``direct``: no socket at all -- the run calls the servicer of the
      :attr:`policy` it serves through ``carla_driver_interface.inprocess``, with
      the same messages serialized to the same bytes as on the wire. Only with
      :attr:`policy`: a policy in another process has to be dialled.
    """

    timeout_s: float = 60.0
    """Per-RPC deadline in seconds."""

    policy_timestep_s: float = 0.1
    """Interval between ``drive`` calls.

    Must be a positive integer multiple of the simulation step (0.05 s at CARLA's
    20 Hz), matching ``RuntimeConfig.policy_timestep_s`` upstream; any other value
    is refused when the config is built (within 1e-9 s).  Between policy
    steps the cached plan keeps being tracked, so control is still applied every tick.
    """

    planning_timestep_s: Optional[float] = None
    """Independent plan cadence for T4Scene control mode, in simulated seconds."""

    simulation_timestep_s: float = FIXED_DELTA_SECONDS
    """Physics tick used to schedule requests and build live T4Scene history."""

    cameras: Tuple[DriverCameraConfig, ...] = (DriverCameraConfig(),)
    """Cameras rendered and streamed to the policy."""

    image_quality: int = 90
    """JPEG quality (1-100) for the streamed camera frames: a whole number
    (``90``, or ``90.0`` kept as ``90``; not a bool or a string)."""

    lidars: Tuple[DriverLidarConfig, ...] = ()
    """LiDARs mounted on the ego, their sweeps sent in ``CarlaRendererData.lidar``.

    None by default: a sweep is megabytes per policy step and most policies read none.
    Needs :attr:`send_renderer_data`.
    """

    warmup_s: float = 0.0
    """Length of a run-up onto the scenario's first frame, or 0 for none (not
    negative).

    A policy that reads a history (past LiDAR maps, past poses) has none at the
    first step and plans as if the ego had stood still.  With a run-up, the
    ``warmup_s`` before the first frame are played by rule: every vehicle is
    carried along its lane, and every pedestrian in a straight line, onto its
    first-frame pose at its initial speed, with the policy planning all the way
    but not driving and the lights frozen.  The scenario's clock starts on
    arrival.  Set it to the history the policy reads.
    """

    route_horizon_m: float = 80.0
    """How far ahead the route sent to the policy extends, from its first
    waypoint, which is level with the rig (the rear axle), out to and
    including this: 80 m at 2 m is 41 points, the last at 80 m, with or
    without a route line; positive."""

    route_resolution_m: float = 2.0
    """Spacing between route waypoints, from the first, level with the rig,
    out to and including ``route_horizon_m``; positive."""

    rear_axle_offset_m: Optional[float] = None
    """Distance from the CARLA actor origin back to the rig origin.

    alpasim places the rig origin at the rear-axle centre projected to the ground while
    CARLA places the actor origin at the vehicle centre.  ``None`` derives the offset
    from the vehicle's rear wheels, else its bounding box.  The wheels' world
    positions are read in metres (CARLA 1.0, mini_carla) first, then in
    centimetres (CARLA 0.9.x), and a unit is taken only when every rear wheel's whole
    position is plausible in the actor's frame; CARLA 0.10's zero positions and
    wheels implausible in both units leave the box.  Set it explicitly (e.g.
    ``-1.4``) if the derived value looks wrong.
    """

    send_ground_truth: bool = False
    """Whether to also call ``submit_recording_ground_truth`` on every route update.

    CARLA has no recording, so the reference sent is the route itself: its waypoints
    in the rig frame, headed along the path and spaced ``policy_timestep_s`` apart in
    time.  This is the recorded-trajectory channel, unrelated to the CARLA ground
    truth in ``renderer_data`` (see :attr:`send_renderer_data`).
    """

    send_renderer_data: bool = True
    """Whether to send CARLA ground truth in ``DriveRequest.renderer_data``.

    The alpasim contract carries no traffic lights and no other road users, so a
    policy that reasons about either reads them from this extension payload.
    Policies that ignore it are unaffected; policies that read it treat an absent
    payload as "no light applies, no traffic present" **without erroring**, which
    silently disables every rule that depends on the world outside the ego.
    """

    send_actor_ground_truth: bool = True
    """Whether the payload includes the other road users' poses and velocities.

    Vehicles, pedestrians and props (``vehicle.*``, ``walker.*``,
    ``static.prop.*``), within :attr:`actor_horizon_m` and, with
    :attr:`actor_sensors`, seen by one of them.
    """

    traffic_light_sight_distance_m: float = 60.0
    """How far down its own lane the ego looks for the light governing it.

    0 falls back to CARLA's ``is_at_traffic_light()``, whose trigger volumes are
    about a metre thick -- a policy learns of a red light on arrival, too late to
    stop from any ordinary speed.  Not negative.
    """

    actor_horizon_m: float = 300.0
    """Radius within which other vehicles, pedestrians and props are reported to
    the policy (``renderer_data.actors``), measured in 3D from the ego; not
    negative (0 reports none).  A circle only: :attr:`actor_sensors` narrows it
    to what the ego's sensors see.  A policy this run serves is told the range
    (:attr:`actor_range_m`).  300 m, so that the STL driver, which holds a pass
    while the way round needs to see farther than that, can go round a parked
    car on a 50 km/h road, from where it waits for the pass too (about 268 m;
    #3721)."""

    actor_sensors: Tuple[ActorSensorConfig, ...] = ()
    """Sensors whose view limits the road users reported to the policy.

    Empty (the default) reports every one within :attr:`actor_horizon_m`.
    Otherwise an actor within the horizon is reported only when part of its
    footprint is within the range and horizontal field of view of at least one
    of these, mounted on the ego (:mod:`~.actor_visibility`).  They render
    nothing; logical ids are unique.
    """

    actor_occlusion: bool = False
    """Whether a road user hidden behind another, from every sensor of
    :attr:`actor_sensors`, goes unreported.  Road users and props hide one
    another by their footprints, and the map's static background, where it
    has one, hides them too (:mod:`~.actor_visibility`).  Needs
    :attr:`actor_sensors`."""

    random_seed: Optional[int] = None
    """Seed handed to the policy in ``start_session``; ``None`` hands it the run's
    seed (:mod:`~autoware_carla_scenario.seed`)."""

    map_dir: Union[str, bool, None] = None
    """Where the world's map is written at scenario start, as ``<map_dir>/<map_id>/``.

    A policy reads it from its own copy of the directory, by the ``map_id`` every
    ``CarlaRendererData`` carries, and resolves ``CarlaRendererData.traffic_lights``
    against it (``carla_driver_interface.hdmap``).  ``None``, the default, writes
    it to the user's cache (:func:`~.hdmap_files.default_map_dir`,
    ``~/.cache/autoware_carla_scenario/driver_maps``), where later runs reuse
    it; ``False`` writes no map and sends no lights (#3621).  Needs
    :attr:`send_renderer_data`.  :attr:`map_directory` is where it goes.
    """

    map_formats: Tuple[str, ...] = ("lanelet2",)
    """The formats to write, by roadgen exporter name.  The OpenDRIVE source,
    roadgen's IR and its read trace are always written as well (empty when no
    format is converted); a policy resolves lights through them."""

    lanelet2_path: Optional[str] = None
    """A local Lanelet2 (``.osm``) file written into the map set as its Lanelet2 map,
    as it is, instead of the one roadgen converts from the world's OpenDRIVE.

    Implies ``lanelet2`` in :attr:`map_formats`.  The file carries no roadgen
    trace; a policy resolving lights against it (``carla_driver_interface`` 2.3 or
    later) finds each light on the map instead, as the first traffic-light element
    on or ahead of its stop point.  Its ``local_x`` / ``local_y`` must be the
    ``local`` frame.  roadgen is needed only for the
    other formats :attr:`map_formats` names, if any.  Needs :attr:`map_dir`.
    """

    t4_scene: bool = False
    """Whether every drive also carries the rollout so far as a T4Scene
    (``CarlaRendererData.t4_scene``), the exchange format of tier4/T4Scene,
    for a policy that plans from scenes (``carla_driver_interface``'s
    ``T4SceneDriver``).

    History only, the current row last -- the drive's own tick, whatever
    :attr:`policy_timestep_s` -- and the rows before it 0.1 s apart, in
    Autoware's ``map`` frame (docs/t4_scene.md): the ego with what the policy
    is told of it, the road users near it, the lights, the current LiDAR
    sweep, the route and the goal. Its map, the run's Lanelet2 map, is written into the map set once as
    the ``t4`` format. Needs :attr:`send_renderer_data` and :attr:`map_dir`,
    and carla-driver-interface 2.6.0 or later. Every other observation is sent as
    before.
    """

    t4_scene_history_s: float = 3.0
    """How far back a scene reaches, the current row aside: its rows are 0.1 s
    apart, so this is a multiple of 0.1 s (within 1e-9 s), not negative.
    A run younger than this sends the rows it has."""

    t4_scene_wheel_base_m: Optional[float] = None
    """The ego's wheel base (positive), written in the scenes' ego shape;
    ``None`` leaves it out (CARLA 0.10 reports no wheel positions)."""

    t4_scene_goal: str = "scenario"
    """The scenes' goal: ``scenario``, where the scenario routes the ego
    (none without a ``route_to``), at its lanelet's elevation there;
    ``road_ahead``, the far end of the road ahead the policy is sent
    (``route_horizon_m``), where a policy reading the egodriver observations
    has its goal, at the ego's elevation (the road ahead is planar)."""

    t4_scene_map: str = "run"
    """The map the scenes are on: ``run``, the run's own Lanelet2 map;
    ``map_set``, the map set's (``map_dir``, the one a policy reading the
    egodriver observations is given -- roadgen's from the world's OpenDRIVE,
    or ``lanelet2_path``), so a scene policy reads the same map as one of
    those."""

    t4_scene_cameras: bool = False
    """Whether the scenes also carry :attr:`cameras`' images, new on each
    drive, on the current row: uncompressed RGB, as rendered, so a drive grows
    by three bytes a pixel (6.2 MB for 1920x1080).  Needs :attr:`t4_scene`
    and a camera.  The egodriver observations carry the images as before."""

    output_mode: str = "trajectory"
    """Track the policy's trajectory, or apply its T4Scene control output directly."""

    carla_protocol: bool = False
    """Use the single CARLA decision RPC for a T4Scene trajectory policy."""

    @property
    def uses_carla_protocol(self) -> bool:
        """Control mode always uses the CARLA decision RPC."""
        return self.carla_protocol or self.output_mode == "control"

    def check_lateral_controller(self, mpc_enabled: bool) -> None:
        """Ensure the policy and the ACS lateral controller cannot both steer."""
        if self.output_mode == "control" and mpc_enabled:
            raise ValueError(
                "driver.output_mode=control cannot use driver.lateral.controller=mpc"
            )

    def __post_init__(self) -> None:
        # First: the checks below compare the numbers.
        self._check_types()
        if not isinstance(self.output_mode, str) or self.output_mode not in (
            "trajectory",
            "control",
        ):
            raise ValueError(
                "driver.output_mode must be 'trajectory' or 'control', "
                f"got {self.output_mode!r}"
            )
        if self.transport not in DRIVER_TRANSPORTS:
            raise ValueError(
                "driver.transport must be one of tcp, unix, direct, "
                f"got {self.transport!r}"
            )
        if self.transport == "direct" and self.policy is None:
            raise ValueError(
                "driver.transport=direct calls a policy this run serves itself, "
                "and driver.policy is unset; set driver.policy, or use "
                "driver.transport=tcp (or unix) to dial a policy at driver.address"
            )
        if self.policy_settings is not None and self.policy is None:
            raise ValueError(
                "driver.policy_settings builds the policy this run serves, and "
                "driver.policy is unset; set driver.policy, or give the settings "
                "to the policy serving at driver.address where it is started"
            )
        if (
            self.transport == "unix"
            and self.policy is None
            and not self.address.startswith("unix:")
            and not self.address.startswith("unix-abstract:")
        ):
            raise ValueError(
                "driver.transport=unix dials driver.address when driver.policy is "
                "unset, so it must name a Unix socket (unix:///path/policy.sock), "
                f"got {self.address!r}"
            )
        camera_ids = [camera.logical_id for camera in self.cameras]
        if len(set(camera_ids)) != len(camera_ids):
            raise ValueError(f"camera logical ids must be unique, got {camera_ids}")
        ids = [lidar.logical_id for lidar in self.lidars]
        if len(set(ids)) != len(ids):
            raise ValueError(f"LiDAR logical ids must be unique, got {ids}")
        sensor_ids = [sensor.logical_id for sensor in self.actor_sensors]
        if len(set(sensor_ids)) != len(sensor_ids):
            raise ValueError(
                f"driver.actor_sensors logical ids must be unique, got {sensor_ids}"
            )
        if self.actor_occlusion and not self.actor_sensors:
            raise ValueError(
                "driver.actor_occlusion hides road users from the sensors of "
                "driver.actor_sensors, which is empty; add a sensor, or set "
                "actor_occlusion=false"
            )
        if self.lanelet2_path is not None and self.map_dir is False:
            raise ValueError(
                "driver.lanelet2_path is written into the map set under "
                "driver.map_dir, which is false (no map); leave map_dir unset "
                "for the default directory, or name one"
            )
        if self.t4_scene and (self.map_dir is False or not self.send_renderer_data):
            raise ValueError(
                "driver.t4_scene rides in renderer_data and references its map in "
                "the map set: it needs driver.send_renderer_data and a map "
                "(driver.map_dir unset, or a directory; not false)"
            )
        if self.t4_scene_cameras:
            self._check_t4_scene_cameras()
        if (
            self.carla_protocol
            and self.output_mode == "trajectory"
            and not self.t4_scene
        ):
            raise ValueError(
                "driver.carla_protocol in trajectory mode requires driver.t4_scene"
            )
        if self.t4_scene_goal not in ("scenario", "road_ahead"):
            raise ValueError(
                "driver.t4_scene_goal must be 'scenario' or 'road_ahead', got "
                f"{self.t4_scene_goal!r}"
            )
        if self.t4_scene_map not in ("run", "map_set"):
            raise ValueError(
                f"driver.t4_scene_map must be 'run' or 'map_set', got {self.t4_scene_map!r}"
            )
        if self.t4_scene_history_s < 0.0:
            raise ValueError(
                f"driver.t4_scene_history_s must not be negative, got {self.t4_scene_history_s}"
            )
        seed = self.random_seed
        if seed is not None:
            # A whole number, not negative, as the run's seed: not 1.9 or
            # True, which the session would be handed as 1.
            check_seed("driver.random_seed", seed)
        self._check_numbers()

    def _check_t4_scene_cameras(self) -> None:
        """Refuse scenes' images there is nothing to put in, or that do not
        fit in a drive: over gRPC each would fail only once the run drives."""
        if not self.t4_scene or not self.cameras:
            raise ValueError(
                "driver.t4_scene_cameras puts driver.cameras' images in the "
                "drives' T4Scenes: it needs driver.t4_scene and a camera"
            )
        if self.transport == "direct":
            return
        from carla_driver_interface.protocol import (  # noqa: PLC0415
            MAX_MESSAGE_BYTES,
        )

        images = sum(3 * cam.image_width * cam.image_height for cam in self.cameras)
        room = MAX_MESSAGE_BYTES - _T4_SCENE_REST_BYTES
        if images > room:
            raise ValueError(
                f"driver.t4_scene_cameras: the images of one drive are {images} "
                f"bytes uncompressed, and a drive over gRPC has room for {room}: "
                "use smaller or fewer cameras, or driver.transport=direct"
            )

    @property
    def map_directory(self) -> Optional[str]:
        """Where the map sets are written: :attr:`map_dir` when it names a
        directory, :func:`~.hdmap_files.default_map_dir` when it is unset, and
        ``None`` (no map) when it is ``False``.

        Raises:
            ValueError: :attr:`map_dir` unset, with no home directory and no
                absolute ``XDG_CACHE_HOME`` to put the default one in.
        """
        if self.map_dir is False:
            return None
        if isinstance(self.map_dir, str):
            return self.map_dir
        try:
            return str(hdmap_files.default_map_dir())
        except RuntimeError as exc:
            raise ValueError(
                "driver.map_dir is unset, and its default directory, in the user "
                f"cache, has no place: {exc}; set XDG_CACHE_HOME or "
                "driver.map_dir, or driver.map_dir=false for no map"
            ) from exc

    @property
    def actor_range_m(self) -> Optional[float]:
        """How far ahead of the ego road users are reported to the policy, m,
        as one range (:func:`~.actor_visibility.reported_range_m`):
        :attr:`actor_horizon_m`, or, with :attr:`actor_sensors`, the longest
        range of a sensor that sees forward, capped by it.  0 without
        :attr:`send_actor_ground_truth` (none reported); ``None`` without
        :attr:`send_renderer_data` (no report at all).  It may be infinite.

        The egodriver contract carries none, so it is lent to a policy this
        run serves that takes it (``lend_actor_range``, stl_driver's: road
        beyond it is unseen, not empty; #3721).
        """
        if not self.send_renderer_data:
            return None
        if not self.send_actor_ground_truth:
            return 0.0
        return reported_range_m(self.actor_horizon_m, self.actor_sensors)

    @property
    def t4_scene_history_rows(self) -> int:
        """The rows a scene holds, the current one included:
        :attr:`t4_scene_history_s` in 0.1 s rows, plus one (3.0 s is 31)."""
        return _t4_scene_history_rows(self.t4_scene_history_s)

    def _check_types(self) -> None:
        """Read the switches strictly, and refuse a number field holding a
        bool or a string.

        Hydra does not coerce a switch either, and ``bool("false")`` is true
        (#1760), so ``send_ground_truth``,
        ``send_renderer_data``, ``send_actor_ground_truth`` and ``t4_scene``
        are read with :func:`~autoware_carla_scenario.config_flags.check_flag`
        (a boolean, ``"true"``/``"false"`` and the other spellings, 1 or 0)
        and kept as bools, before :meth:`__post_init__` reads ``t4_scene``.

        The mapping is not coerced, and Hydra reads ``=true`` as a bool, which
        a number check takes as 1 and the T4 dataset's ``float()``/``int()``
        read as 1: ``policy_timestep_s=true`` would drive at a 1 s step and
        ``image_quality=true`` encode at quality 1 (#1506).  The JPEG quality
        is kept as an int (``90.0`` as ``90``), as a camera's size is.
        """
        object.__setattr__(
            self,
            "send_ground_truth",
            check_flag("driver.send_ground_truth", self.send_ground_truth),
        )
        object.__setattr__(
            self,
            "send_renderer_data",
            check_flag("driver.send_renderer_data", self.send_renderer_data),
        )
        object.__setattr__(
            self,
            "send_actor_ground_truth",
            check_flag("driver.send_actor_ground_truth", self.send_actor_ground_truth),
        )
        object.__setattr__(
            self, "t4_scene", check_flag("driver.t4_scene", self.t4_scene)
        )
        object.__setattr__(
            self,
            "t4_scene_cameras",
            check_flag("driver.t4_scene_cameras", self.t4_scene_cameras),
        )
        object.__setattr__(
            self,
            "carla_protocol",
            check_flag("driver.carla_protocol", self.carla_protocol),
        )
        object.__setattr__(
            self,
            "actor_occlusion",
            check_flag("driver.actor_occlusion", self.actor_occlusion),
        )
        # Not coerced: a null address would be dialled as "None", or fail
        # naming no key (#2228).  Left out, it is the default.
        if not isinstance(self.address, str) or not self.address:
            raise ValueError(
                "driver.address must be a non-empty string (host:port, or "
                "unix:///path/policy.sock); leave it out for the default "
                f"localhost:50051, got {self.address!r}"
            )
        # Null keeps its meaning (no policy served; the map in the user
        # cache); an empty string is no name: policy '' failed at session
        # start, map_dir '' wrote the map set into the working directory
        # (#2241).  map_dir false is no map (#3621); true is refused, as it
        # names no directory and the default is null.
        map_dir = self.map_dir
        if isinstance(map_dir, str) and map_dir.strip().lower() == "false":
            # A quoted 'false', as the switches read it, not a directory.
            map_dir = False
            object.__setattr__(self, "map_dir", False)
        for key, optional in (
            ("policy", self.policy),
            ("policy_settings", self.policy_settings),
            ("map_dir", None if map_dir is False else map_dir),
        ):
            if optional is not None and (
                not isinstance(optional, str) or not optional.strip()
            ):
                also = ", or false (no map)" if key == "map_dir" else ""
                raise ValueError(
                    f"driver.{key} must be a non-empty string, or null{also}, "
                    f"got {optional!r}"
                )
        self._check_map_formats()
        for key, value in (
            ("timeout_s", self.timeout_s),
            ("policy_timestep_s", self.policy_timestep_s),
            ("warmup_s", self.warmup_s),
            ("route_horizon_m", self.route_horizon_m),
            ("route_resolution_m", self.route_resolution_m),
            ("traffic_light_sight_distance_m", self.traffic_light_sight_distance_m),
            ("actor_horizon_m", self.actor_horizon_m),
            ("t4_scene_history_s", self.t4_scene_history_s),
        ):
            _number(f"driver.{key}", value)
        _number("driver.simulation_timestep_s", self.simulation_timestep_s)
        if self.planning_timestep_s is not None:
            _number("driver.planning_timestep_s", self.planning_timestep_s)
        offset = self.rear_axle_offset_m
        if offset is not None:
            _number("driver.rear_axle_offset_m", offset)
        wheel_base = self.t4_scene_wheel_base_m
        if wheel_base is not None:
            _number("driver.t4_scene_wheel_base_m", wheel_base)
        quality = check_whole_number("driver.image_quality", self.image_quality)
        if not 1 <= quality <= 100:
            raise ValueError(f"driver.image_quality must be 1-100, got {quality}")
        object.__setattr__(self, "image_quality", quality)

    def _check_map_formats(self) -> None:
        """Refuse a :attr:`map_formats` the map set cannot be written in, as
        the config is read rather than at scenario start, where the export
        named no ``driver.`` key (#2241).

        Each format is a name of :data:`~.hdmap_files.MAP_FORMATS`; ``t4``,
        the run's Lanelet2 map as the T4Scenes reference it, is never
        converted, so it needs :attr:`t4_scene`, which writes it.
        """
        for index, name in enumerate(self.map_formats):
            if not isinstance(name, str) or name not in MAP_FORMATS:
                raise ValueError(
                    f"driver.map_formats[{index}] must be one of "
                    f"{sorted(MAP_FORMATS)}, got {name!r}"
                )
        if "t4" in self.map_formats and not self.t4_scene:
            raise ValueError(
                "driver.map_formats names t4, the run's Lanelet2 map as the "
                "T4Scenes reference it, which only driver.t4_scene writes; set "
                "driver.t4_scene=true, or leave t4 out, got "
                f"{list(self.map_formats)!r}"
            )

    def _check_numbers(self) -> None:
        """Refuse the numbers a NaN or an infinity would silently break.

        Hydra reads ``=nan`` and ``=inf`` as floats, and a NaN fails every
        comparison: a NaN deadline waits for the policy forever, a NaN step
        fails mid-run, and an infinite run-up or route never ends.  The policy
        step must also be a positive multiple of the tick.
        """
        for key, seconds in (
            ("timeout_s", self.timeout_s),
            ("policy_timestep_s", self.policy_timestep_s),
        ):
            if not math.isfinite(seconds) or seconds <= 0.0:
                raise ValueError(
                    f"driver.{key} must be positive and finite, got {seconds}"
                )
        # The policy is asked on the first tick at or after each step, so a
        # step between two ticks would run on the next one while each drive()
        # still asked for a plan that far ahead (#952).
        tick = self.simulation_timestep_s
        tick_multiple(tick, "driver.simulation_timestep_s", 1e-6)
        tick_multiple(self.policy_timestep_s, "driver.policy_timestep_s", tick)
        if self.planning_timestep_s is not None:
            if self.output_mode != "control" or not self.t4_scene:
                raise ValueError(
                    "driver.planning_timestep_s requires T4Scene control mode"
                )
            tick_multiple(self.planning_timestep_s, "driver.planning_timestep_s", tick)
        if self.t4_scene:
            tick_multiple(T4_SCENE_ROW_S, "T4Scene history spacing", tick)
        for key, value in (
            ("warmup_s", self.warmup_s),
            ("route_horizon_m", self.route_horizon_m),
            ("route_resolution_m", self.route_resolution_m),
            ("t4_scene_history_s", self.t4_scene_history_s),
        ):
            if not math.isfinite(value):
                raise ValueError(f"driver.{key} must be finite, got {value}")
        # The scene's rows are 0.1 s apart: a value between two would be
        # rounded to one of them, half a row down (#3538).
        _t4_scene_history_rows(self.t4_scene_history_s)
        for key, optional in (
            ("rear_axle_offset_m", self.rear_axle_offset_m),
            ("t4_scene_wheel_base_m", self.t4_scene_wheel_base_m),
        ):
            if optional is not None and not math.isfinite(optional):
                raise ValueError(f"driver.{key} must be finite, got {optional}")
        # An infinite sight distance or actor horizon means "all of them".
        for key, distance in (
            ("traffic_light_sight_distance_m", self.traffic_light_sight_distance_m),
            ("actor_horizon_m", self.actor_horizon_m),
        ):
            if math.isnan(distance):
                raise ValueError(f"driver.{key} must be a number, got {distance}")
        self._check_ranges()

    def _check_ranges(self) -> None:
        """Refuse the lengths and durations out of their domain (#2277).

        0 keeps its documented meaning where it has one: no run-up
        (``warmup_s``), CARLA's own light trigger (``traffic_light_sight_distance_m``),
        no road user reported (``actor_horizon_m``); a negative one has none.
        A route that reaches no way ahead, or whose waypoints are no distance
        apart, would send the policy an empty route every step, and a wheel
        base is a length.
        """
        for key, value in (
            ("warmup_s", self.warmup_s),
            ("traffic_light_sight_distance_m", self.traffic_light_sight_distance_m),
            ("actor_horizon_m", self.actor_horizon_m),
        ):
            if value < 0.0:
                raise ValueError(f"driver.{key} must not be negative, got {value!r}")
        # The run-up is played tick by tick: a finite length whose tick count
        # overflows a float (1e308 s) would raise an OverflowError when the
        # scenario starts, not here (#3005).
        if not math.isfinite(float(self.warmup_s) / self.simulation_timestep_s):
            raise ValueError(
                "driver.warmup_s must be a finite number of "
                f"{self.simulation_timestep_s} s ticks, got {self.warmup_s!r}"
            )
        for key, value in (
            ("route_horizon_m", self.route_horizon_m),
            ("route_resolution_m", self.route_resolution_m),
        ):
            if not value > 0.0:
                raise ValueError(f"driver.{key} must be positive, got {value!r}")
        wheel_base = self.t4_scene_wheel_base_m
        if wheel_base is not None and not wheel_base > 0.0:
            raise ValueError(
                "driver.t4_scene_wheel_base_m must be positive, or null to leave "
                f"it out, got {wheel_base!r}"
            )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "DriverClientConfig":
        """Return a client config built from a plain mapping (e.g. a Hydra node).

        The ``cameras`` entry is converted to :class:`DriverCameraConfig` objects,
        ``lidars`` to :class:`DriverLidarConfig` and ``actor_sensors`` to
        :class:`~.actor_visibility.ActorSensorConfig` ones; a
        ``control``, a ``lateral`` and a ``bridge`` entry, if present, are ignored --
        the controller is configured via :meth:`ControlConfig.from_mapping` and
        :meth:`~.autoware_lateral.LateralChainConfig.from_mapping`, and the bridge by
        the entity's ``bridge`` arguments.

        Raises:
            ValueError: If *mapping* holds a key this config does not define.
        """
        from ..utils.config import (
            checked_mapping_list,  # noqa: PLC0415
            checked_str_list,  # noqa: PLC0415
        )
        from ..utils.config import checked_options as _checked  # noqa: PLC0415

        values = _checked(cls, mapping, ignore={"control", "bridge", "lateral"})
        cameras = values.pop("cameras", None)
        if cameras is not None:
            values["cameras"] = tuple(
                DriverCameraConfig.from_mapping(camera, key=f"driver.cameras[{index}]")
                for index, camera in enumerate(
                    checked_mapping_list("driver.cameras", cameras)
                )
            )
        sensors = values.pop("actor_sensors", None)
        if sensors is not None:
            values["actor_sensors"] = tuple(
                ActorSensorConfig.from_mapping(
                    sensor, key=f"driver.actor_sensors[{index}]"
                )
                for index, sensor in enumerate(
                    checked_mapping_list("driver.actor_sensors", sensors)
                )
            )
        lidars = values.pop("lidars", None)
        if lidars is not None:
            values["lidars"] = tuple(
                DriverLidarConfig.from_mapping(lidar, key=f"driver.lidars[{index}]")
                for index, lidar in enumerate(
                    checked_mapping_list("driver.lidars", lidars)
                )
            )
        # A list of strings: a bare string would be read as its characters
        # (driver.map_formats=lanelet2 as l, a, n, ...; #2241).
        formats = values.pop("map_formats", None)
        if formats is not None:
            values["map_formats"] = tuple(
                checked_str_list("driver.map_formats", formats)
            )
        return cls(**values)


@dataclass
class EgoObservation:
    """The ego state handed to the driver for one policy step.

    Attributes:
        timestamp_us: Simulation time of this observation, in microseconds.
        pose: Ego rig pose in the local frame (right-handed).
        linear_velocity: ``(3,)`` velocity in the rig frame, m/s.
        angular_velocity: ``(3,)`` angular velocity in the rig frame, rad/s.
        linear_acceleration: ``(3,)`` acceleration in the rig frame, m/s^2.
        speed_mps: Ground speed magnitude, m/s.
    """

    timestamp_us: int
    pose: Pose
    linear_velocity: npt.NDArray[np.float64]
    angular_velocity: npt.NDArray[np.float64]
    linear_acceleration: npt.NDArray[np.float64]
    speed_mps: float


@dataclass(frozen=True)
class PolicyStep:
    """Decisions requested now and the next policy deadline in simulation time."""

    plan: bool
    control: bool
    query_us: int


@dataclass
class DriveOutcome:
    """The driver's answer to one ``drive`` call.

    Attributes:
        trajectory: Planned trajectory in the **local** frame, as returned on the wire.
        terminate_session: When ``True`` the policy asked to end the rollout early.
        debug_info: Raw ``unstructured_debug_info`` bytes from the response.  The
            alpasim contract deliberately leaves this unstructured.
        policy_name: Policy name, when the response carried a decodable
            ``CarlaDriveDebugInfo``.
        inference_seconds: How long the policy took, from the same message.
        debug_scalars: Free-form diagnostics the policy chose to surface.
        turn_indicator: The turn indicators the policy commands with this plan
            (``VehicleCommand.turn_indicator``, numbered as Autoware's
            ``TurnIndicatorsCommand``: 0 no command, 1 off, 2 left, 3 right).
            0 leaves the indicators as they are.
        control_output: The synchronous T4Scene command in control mode, or
            ``None`` if the policy did not give one.
        planning_output: The serialized T4Scene plan from the CARLA RPC, in
            its ego frame until the runtime binds it to the observed pose.
    """

    trajectory: Trajectory
    terminate_session: bool = False
    debug_info: bytes = b""
    policy_name: str = ""
    inference_seconds: float = 0.0
    debug_scalars: Dict[str, float] = field(default_factory=dict)
    turn_indicator: int = 0
    control_output: Optional[ControlOutput] = None
    planning_output: bytes = b""


class BaseEgoDriverClient(ABC):
    """Abstract client for a driver policy that plans on behalf of the ego vehicle.

    Implementations own whatever transport they need.  The lifecycle is:

    1. :meth:`start_session` once, after the ego actor exists.
    2. :meth:`submit_route` once the route is known, then on every policy step
       :meth:`submit_image_observation` / :meth:`submit_egomotion_observation`
       (and, when enabled, :meth:`submit_recording_ground_truth`) followed by
       :meth:`drive`.
    3. :meth:`close_session` during teardown.

    Args:
        config: Connection and cadence settings.
    """

    _config: DriverClientConfig

    def __init__(self, config: DriverClientConfig) -> None:
        self._config = config

    @property
    def config(self) -> DriverClientConfig:
        """Return the client configuration."""
        return self._config

    @abstractmethod
    def start_session(
        self,
        session_uuid: str,
        scene_id: str,
        *,
        rear_axle_offset_m: float = 0.0,
        box: Optional["EgoBox"] = None,
        steering: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Open a rollout session with the policy.

        Args:
            session_uuid: Identifier correlating every subsequent call.
            scene_id: Human-readable scene name for the policy's debug output.
            rear_axle_offset_m: Where the rig origin (the rear axle) is from the
                actor origin, along the actor's x axis (negative behind).  The
                cameras are mounted relative to the actor origin, so the pose
                each is declared at in the rig is its mount moved by this.
            box: The ego's bounding box, its centre in the rig
                (:func:`~autoware_carla_scenario.driver.observation.ego_box`),
                declared as the vehicle's ``bounding_box`` and
                ``rig_to_bounding_box``; ``None`` declares none.
            steering: The ego's steering as a driver plans by it
                (:meth:`~autoware_carla_scenario.driver.control.VehicleSteering.for_driver`).
                The egodriver contract carries none, so it is lent to a policy
                this run serves itself that takes it
                (``lend_vehicle_steering``); ``None`` lends none.
        """
        ...

    def lend_vehicle_type(self, session_uuid: str, vehicle_type: str) -> None:  # noqa: B027
        """Tell the policy the CARLA blueprint of session *session_uuid*'s
        ego, before :meth:`start_session` opens it.

        The egodriver contract carries none, so a client lends it to a
        policy its run serves itself that takes it (``lend_vehicle_type``,
        stl_driver's, which drives the vehicle by the tracking errors
        measured for it). This one lends nothing; a client that cannot lend
        it need not override this.
        """

    def lend_session_timing(  # noqa: B027
        self, session_uuid: str, replan_period_s: float, tick_s: float
    ) -> None:
        """Tell the policy session *session_uuid*'s timing -- the period it
        is asked for plans at and the simulation tick, s -- before
        :meth:`start_session` opens it, as :meth:`lend_vehicle_type` lends
        the ego's blueprint (``lend_session_timing``, stl_driver's, which
        reckons the ego's response time from it). This one lends nothing.
        """

    def lend_actor_range(self, session_uuid: str, range_m: float) -> None:  # noqa: B027
        """Tell the policy how far ahead of session *session_uuid*'s ego road
        users are reported, m (:attr:`DriverClientConfig.actor_range_m`),
        before :meth:`start_session` opens it, as :meth:`lend_session_timing`
        lends its timing (``lend_actor_range``, stl_driver's: road beyond it
        is unseen, not empty; #3721). This one lends nothing.
        """

    @abstractmethod
    def submit_route(
        self,
        timestamp_us: int,
        waypoints_in_rig: npt.NDArray[np.float64],
    ) -> None:
        """Send the route the ego should follow.

        Args:
            timestamp_us: Simulation time the waypoints are valid at.
            waypoints_in_rig: ``(N, 3)`` array of waypoints in the rig frame.
        """
        ...

    @abstractmethod
    def submit_image_observation(
        self,
        logical_id: str,
        frame_start_us: int,
        frame_end_us: int,
        image_bytes: bytes,
    ) -> None:
        """Send one encoded camera frame.

        Args:
            logical_id: Camera the frame came from.
            frame_start_us: Exposure start time.
            frame_end_us: Exposure end time.
            image_bytes: Encoded image payload (JPEG).
        """
        ...

    @abstractmethod
    def submit_egomotion_observation(
        self, observations: Sequence[EgoObservation]
    ) -> None:
        """Send the ego's estimated poses and dynamic states since the last step.

        Args:
            observations: One entry per simulation tick since the previous call, in
                strictly increasing time order.  The upstream runtime sends every
                tick, not only the newest, so a policy that builds an ego-history
                feature sees the intermediate poses.
        """
        ...

    @abstractmethod
    def submit_recording_ground_truth(
        self, timestamp_us: int, trajectory_in_rig: Trajectory
    ) -> None:
        """Send the reference trajectory the ego is expected to follow.

        Args:
            timestamp_us: Simulation time the trajectory is valid at.
            trajectory_in_rig: Reference poses in the rig frame at *timestamp_us*.
        """
        ...

    @abstractmethod
    def drive(
        self,
        time_now_us: int,
        time_query_us: int,
        renderer_data: bytes = b"",
    ) -> DriveOutcome:
        """Ask the policy for a plan.

        Args:
            time_now_us: Planning time; the plan is anchored to the pose at this instant.
            time_query_us: The instant the runtime will next advance to.
            renderer_data: Serialized ``carla_driver.v0.CarlaRendererData`` giving
                the policy CARLA ground truth (traffic light, other road users,
                speed limit).  Empty means "no ground truth available".

        Returns:
            The policy's plan and termination flag.
        """
        ...

    @abstractmethod
    def close_session(self) -> None:
        """Close the session and release the transport.  Must be idempotent."""
        ...

    def camera_sensor_configs(self) -> List[Tuple[str, CarlaCameraSensorConfig]]:
        """Return ``(logical_id, sensor_config)`` for each configured camera."""
        return [
            (camera.logical_id, camera.to_sensor_config())
            for camera in self._config.cameras
        ]
