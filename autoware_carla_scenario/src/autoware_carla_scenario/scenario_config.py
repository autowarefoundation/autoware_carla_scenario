"""Public, reusable configuration dataclasses for scenario packages.

These dataclasses describe the parameters that are **shared** by every
scenario regardless of which package defines it: the CARLA server connection,
the target map, the ego vehicle, per-entity spawn behaviour, NPC vehicles, and
the optional lanelet-constraint sweep section.

They intentionally live at the top level of :mod:`autoware_carla_scenario`
(rather than under ``examples``) so that **external scenario packages** can
import them as a stable public API::

    from autoware_carla_scenario import (
        EgoVehicleConfig,
        MapConfig,
        NpcVehicleConfig,
        ServerConfig,
    )

Scenario-specific dataclasses (e.g. the parameters of a single test) should be
defined by each scenario package itself -- see
:mod:`autoware_carla_scenario.examples.configs` for the built-in examples.

This module has **no heavy dependencies** (no CARLA, no lanelet2), so importing
it is cheap and safe from any environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .constants import FIXED_DELTA_SECONDS
from .number_settings import number_setting
from .seed import check_whole_number
from .traffic.config import TrafficConfig, TrafficManagerBackendConfig
from .traffic.parameters import (
    BicycleParameters,
    PedestrianParameters,
    Spread,
    VehicleParameters,
)
from .value_text import shown

__all__ = [
    "ServerConfig",
    "MapConfig",
    "EntityConfig",
    "EgoVehicleConfig",
    "NpcVehicleConfig",
    "DriverCameraLensSpec",
    "DriverCameraSpec",
    "DriverLidarSpec",
    "DriverControlSpec",
    "DriverLateralSpec",
    "DriverConfig",
    "SweepConfig",
    # Re-exported from `traffic.config` so that a scenario package importing
    # its configuration from one place keeps doing so.
    "TrafficConfig",
    "TrafficManagerBackendConfig",
    "VehicleParameters",
    "PedestrianParameters",
    "BicycleParameters",
    "Spread",
]

#: OmegaConf's mandatory-value marker (``omegaconf.MISSING``), spelled out so
#: that this module does not import omegaconf.  OmegaConf recognises the marker by
#: value (``value == "???"``), not by identity.
MISSING: Any = "???"


# ---------------------------------------------------------------------------
# Common / shared configs
# ---------------------------------------------------------------------------


@dataclass
class ServerConfig:
    """CARLA server connection parameters."""

    host: str = "localhost"
    port: int = 2000

    #: The simulator a run starts when none answers at ``host``:``port``:
    #: ``carla`` (CARLA UE5, ``CarlaUnreal.sh``) or ``mini_carla``, the
    #: rendering-free traffic simulator released with typesafe_carla (the
    #: framework installs it, docs/mini_carla.md).  mini-carla runs the map's
    #: OpenDRIVE (the one ``map.pack`` carries, the ``map.directory`` /
    #: ``map.source`` one, ``map.xodr_path``, or the one read for a CARLA town
    #: and cached), and refuses cameras and LiDARs.  ``in_process`` is
    #: mini-carla running in this interpreter (the in-browser preview under
    #: Pyodide, #3570): registered by typesafe_carla's Pyodide build in the
    #: entry point group ``autoware_carla_scenario.in_process_simulator``,
    #: given the run's map, and never launched.
    backend: str = "carla"

    #: With ``backend: mini_carla`` or ``in_process``, a directory of
    #: ``<Name>.xodr`` files the simulator offers as maps as well as the
    #: run's own; *None*: only the run's map and the built-in ``GridTown``.
    mini_carla_maps_dir: str | None = None

    #: Cooldown (seconds) between consecutive scenario runs.  Gives the
    #: CARLA server time to finish cleanup (destroy actors, restore settings)
    #: before the next scenario connects.  0 disables the cooldown.
    cooldown_seconds: float = 2.0

    #: Maximum number of retries when a scenario run fails after cooldown
    #: (e.g. due to CARLA communication errors or initialization failures).
    #: 0 means no retries -- a failure is immediately propagated.
    cooldown_max_retries: int = 0

    #: Upper bound (Hz) on how fast the tick loop steps the world, or *None*
    #: for as fast as the server allows.  The world only advances when the
    #: runner ticks it, so every client that reads the simulation -- an
    #: external Autoware stack above all -- has to service each tick to see
    #: continuous ``fixed_delta_seconds`` steps.  A client that is slower than
    #: the loop misses ticks and sees the simulation jump instead, which its
    #: own timeout checks read as sensor dropouts.  Capping the rate here
    #: trades wall-clock time for those clients keeping up.  A positive rate
    #: is at least 1e-9 Hz: a slower one's interval overflows time.sleep().
    max_tick_rate_hz: float | None = None

    #: Simulated seconds per world tick. Separate from wall-clock pacing.
    fixed_delta_seconds: float = FIXED_DELTA_SECONDS

    #: ``carla.Weather.FogDensityScale`` for a server the run starts and for
    #: the LiDARs' fog; *None* keeps the server's own (docs/driver_interface.md).
    fog_density_scale: float | None = None

    #: Whether a CARLA the run starts renders with ray tracing, written into
    #: CARLA's user ``Engine.ini``; *None* leaves it as it is (docs/usage.md,
    #: "Run CARLA on a GPU with 8 GB of Memory").
    ray_tracing: bool | None = None

    #: CARLA's rendering quality for a server the run starts
    #: (``-quality-level=``): ``Low`` or ``Epic``; *None* keeps CARLA's own
    #: (``Epic``).  ``Low`` leaves ray tracing on: see ``ray_tracing``.
    quality_level: str | None = None

    #: How the world is reset between the cases of a batch (``--multirun``,
    #: a SLURM task's cases): ``reload`` loads the map again (~5 s a case on
    #: CARLA UE5); ``soft`` destroys what the case spawned and puts the
    #: weather, the episode settings, the traffic lights and the spectator
    #: back as the map was loaded, and loads the map only when that cannot be
    #: done.  ``soft`` is not yet shown to give every case the same result a
    #: reload does (#282): see docs/usage.md, "Resetting the world between
    #: cases", for what it does and does not reset.
    world_reset: str = "reload"

    #: With ``world_reset: soft``, load the map instead of a soft reset on
    #: every this many-th reset; 0 only when a soft reset cannot be done.
    reload_every: int = 0

    #: Where a map's content pack (``map.pack``) is installed for the server
    #: to mount.  *None*: ``AUTOWARE_CARLA_SCENARIO_PACKS_DIR``, else
    #: ``~/.autoware_carla_scenario/packs``.  The server reads the pack at
    #: this path, so a server on another machine needs one it sees there too.
    packs_dir: str | None = None


@dataclass
class MapConfig:
    """Map selection and optional file overrides."""

    #: Built-in CARLA map name (e.g. ``Town10HD_Opt``).  **Required**.
    name: str = MISSING

    #: Optional git repository holding the HD map, as a single URI::
    #:
    #:     git+https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps@main#autoware_maps/Town10HD_Opt
    #:
    #: The repository is cloned into ``~/autoware_data/maps`` -- the same place
    #: Autoware's own setup downloads map datasets to, so a map it already
    #: fetched is used as it sits, unless the source pins a commit (an
    #: unpacked copy records no revision, so a pinned source is always cloned)
    #: -- and its ``lanelet2_map.osm`` becomes this scenario's Lanelet2 map.
    #: See :mod:`autoware_carla_scenario.maps`.
    #:
    #: ``xodr_path`` and ``lanelet2_path`` still win where they are set, so a
    #: single file can be overridden without abandoning the source.
    source: str | None = None

    #: Optional local directory holding the HD map, read in place::
    #:
    #:     map.directory=/path/to/autoware_maps/Town10HD_Opt
    #:
    #: The directory is searched the way a map repository's is: its ``.osm``
    #: (``lanelet2_map.osm`` when there are several), its
    #: ``map_projector_info.yaml`` and any ``.xodr`` it ships.  It may also
    #: name the ``.osm`` itself.  Nothing is cloned and no revision is
    #: recorded.  It wins over ``source``; ``xodr_path`` and ``lanelet2_path``
    #: still win over both.
    directory: str | None = None

    #: Optional path to a custom OpenDRIVE file that overwrites the built-in map.
    #:
    #: Leave it unset for a map whose roads CARLA already ships: the OpenDRIVE
    #: is then read back from CARLA itself and cached, rather than installed
    #: into it.
    xodr_path: str | None = None

    #: Optional path to a Lanelet2 (.osm) file for coordinate transforms.
    lanelet2_path: str | None = None

    #: Overrides the projection the Lanelet2 map is read with -- ``mgrs``,
    #: ``utm``, ``local_xy``, ``local_cartesian`` or ``transverse_mercator``.
    #: Leave it unset to take it from the map's own ``map_projector_info.yaml``,
    #: which is where Autoware reads it from too.  A ``Local`` map is read with
    #: ``local_xy``, from its ``local_x``/``local_y`` tags; ``utm`` reads its
    #: lat/lon instead.
    projector_type: str | None = None

    #: Install :attr:`xodr_path` into the CARLA asset named by the
    #: ``<MAP_NAME>_PATH`` environment variable before the map is loaded,
    #: replacing the road network CARLA ships with it.  Off by default: a map
    #: whose CARLA assets already carry a matching OpenDRIVE keeps its own
    #: (``NishishinjukuMap``'s do not, so ``map=nishishinjuku`` turns it on).
    overwrite_xodr: bool = False

    #: Have roadgen convert the Lanelet2 map to the OpenDRIVE the run drives on,
    #: for a map that has none and is no CARLA town's (``server=mini_carla``;
    #: docs/maps.md).  :attr:`xodr_path`, and one the map ships, win over it.
    #: Off by default: a CARLA town's OpenDRIVE is taken from CARLA.
    generate_xodr: bool = False

    #: Lanelet IDs a sweep leaves out, typically lanelets without a matching
    #: 3D model in CARLA that fail to spawn on.  Nothing reads it but what
    #: names it (``${map.no_3d_model_lanelet_ids}``): the sweep constraints and
    #: ``sweep.exclude``, and a declarative scenario's
    #: ``scenario.route_exclude``, which keeps an unexpanded run's route off
    #: them (#3835); ``autoware_carla_scenario.tools.detect_no_3d_model_lanelets``
    #: finds them.
    no_3d_model_lanelet_ids: List[int] = field(default_factory=list)

    #: The CARLA content pack the map is mounted from, shared through
    #: carla-pack-registry (the ``pack`` extra; docs/content_packs.md)::
    #:
    #:     map.pack=OWNER/REPO/PACK@VERSION   # one pack (newest without @)
    #:     map.pack=OWNER/REPO                # the newest pack providing map.name
    #:
    #: with ``hf:`` before either for a pack repository on Hugging Face.
    #:
    #: The pack is fetched before the run, its Lanelet2 map (the ``autoware``
    #: or ``lanelet2`` data it carries) read as ``map.directory`` would read
    #: it -- ``map.directory`` itself still wins -- and its OpenDRIVE read as
    #: the road network; it is then installed into ``server.packs_dir`` and
    #: mounted on the server before the map is loaded.
    pack: str | None = None

    #: Pins ``map.pack`` to one artifact by its SHA-256, as a lock file would.
    pack_sha256: str | None = None


@dataclass
class EntityConfig:
    """Shared entity parameters for ground projection and spawn retry.

    These settings apply to all vehicle entities (ego and NPC).  The
    defaults are the runner's shipped ``entity`` values
    (``examples/conf/entity/default.yaml``), which ``detect-no-3d-model``
    searches with too, so the lanelets it flags are the ones a run cannot
    project onto.
    """

    #: Search range (m) above the estimated z for the ground projection ray.
    ground_projection_ray_distance_upper: float = 5.0

    #: Search range (m) below the estimated z for the ground projection ray.
    ground_projection_ray_distance_lower: float = 10.0

    #: Maximum number of shifted retries when the initial spawn fails.
    #: 0 disables retries.
    spawn_retry_max_count: int = 10

    #: Lateral shift (metres) per retry attempt when the initial spawn fails:
    #: across the spawn heading, on both sides.
    spawn_retry_t_step: float = 0.1

    #: Vertical shift (metres) per retry attempt.
    spawn_retry_z_step: float = 0.5


@dataclass
class EgoVehicleConfig:
    """Ego vehicle parameters."""

    vehicle_type: str = "vehicle.mini.cooper"
    initial_speed_kmh: float = 0.0

    #: Lanelet where the ego is spawned.
    spawn_lanelet_id: int = 242

    #: Longitudinal offset along the lanelet centerline.
    spawn_s: float = 25.0

    #: Lateral offset from the spawn lanelet's centreline (m), positive to its
    #: left -- a document's ``spawn.t``.
    spawn_t: float = 0.0

    #: Yaw relative to the spawn lanelet's direction of travel (rad), positive
    #: anticlockwise -- a document's ``spawn.heading``.
    spawn_heading: float = 0.0

    #: Lanelet the ego is routed to.  Required for ``entity: autoware``, which
    #: plans its route to it and will not move without one -- though a scenario
    #: may name it in ``setup()`` instead of here.  The other entities are
    #: driven for the ego and read no goal, so ``None`` leaves the run with no
    #: destination stated, which is a run about what happens on the way.
    goal_lanelet_id: int | None = None

    #: Longitudinal offset along the goal lanelet centerline.
    goal_s: float = 0.0

    #: Lanelets the route must pass through, in order, on the way to the goal.
    #: Empty leaves the way there to whatever plans the route -- for Autoware,
    #: the shortest one.  A scenario whose point is the road it takes rather
    #: than where it ends up names them: a drive rendered from a recorded run,
    #: say, where the shortest route leaves the rendered world.  A scenario that
    #: already lists its route lanelets can hand them over in ``setup()`` with
    #: ``derive_waypoints_from_route()`` rather than repeating them here.
    waypoint_lanelet_ids: List[int] = field(default_factory=list)

    #: Which ego entity drives the vehicle.
    #:
    #: * ``"autopilot"`` -- CARLA's TrafficManager (default).
    #: * ``"autoware"`` -- no driver; the actor is left for an external stack.
    #: * ``"carla_driver"`` -- an external policy over the ``egodriver`` gRPC
    #:   contract, configured by the ``driver`` config group.
    #: * ``"ros2"`` -- ROS 2 nodes over DDS, configured by the ``ros2`` config
    #:   group (the ``ros2`` extra).
    #: * ``"hils"`` -- ECUs under test, through a ``scenario-hils`` bridge
    #:   configured by the ``hils`` config group (docs/hils.md).
    entity: str = "autopilot"

    #: ``entity: autoware`` only: spawn the ego for CARLA 1.0's native
    #: Autoware interface -- with ``ros2_autoware_control=true`` and the role
    #: name ``ego``, so the server applies Autoware's control and publishes the
    #: vehicle status itself (docs/autoware.md).  The framework still finds the
    #: ego as ``Ego``.
    native_autoware_interface: bool = False


#: The ``walker_type`` values naming no blueprint but a walker of the server,
#: chosen when the pedestrian spawns: ``pedestrian_entity``'s ``ANY_WALKER``,
#: ``ANY_CHILD`` and ``ANY_ADULT`` (spelled out: this module imports no CARLA).
_ANY_WALKER_TYPES = ("auto", "auto:child", "auto:adult")


def _blueprint_text(key: str, value: Any) -> str:
    """*value* of the blueprint setting *key*, refused unless non-empty text,
    as ``ego.vehicle_type`` is (#2294): ``''``, ``false`` or ``5`` would
    otherwise reach CARLA's blueprint library as is."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{key} must be a CARLA blueprint id (non-empty text), got {shown(value)}"
        )
    return value


def vehicle_type_setting(key: str, value: Any, default: str) -> str:
    """The vehicle blueprint setting *key* (``ego.vehicle_type``, an NPC's
    ``vehicle_type``): *default* when null (#2143), else a ``vehicle.*``
    blueprint id -- the only ids the vehicle spawn takes
    (``entity._spawn.spawn_vehicle_actor``, which looks it up among the
    server's ``vehicle.*`` blueprints) -- so a value it would refuse once
    CARLA and the ego are up is refused before the run (#3880).

    Raises:
        ValueError: naming *key*, for a value that is not text, is blank, or
            names no vehicle (``walker.pedestrian.0015``).
    """
    if value is None:
        return default
    text = _blueprint_text(key, value)
    if not text.startswith("vehicle."):
        raise ValueError(f"{key} must be a vehicle.* blueprint id, got {shown(text)}")
    return text


def walker_type_setting(key: str, value: Any, default: str) -> str:
    """The pedestrian blueprint setting *key*: *default* when null (#2143),
    else a ``walker.*`` blueprint id or one of ``auto``, ``auto:child`` and
    ``auto:adult`` -- what ``entity.pedestrian_entity.PedestrianEntityConfig``
    takes -- so a value it would refuse once CARLA and the ego are up
    (``vehicle.tesla.model3``) is refused before the run (#3880).

    Raises:
        ValueError: naming *key*, for a value that is not text, is blank, or
            names no walker.
    """
    if value is None:
        return default
    text = _blueprint_text(key, value)
    if text not in _ANY_WALKER_TYPES and not text.startswith("walker."):
        choices = ", ".join(repr(choice) for choice in _ANY_WALKER_TYPES)
        raise ValueError(
            f"{key} must be a walker.* blueprint id or one of {choices}, "
            f"got {shown(text)}"
        )
    return text


def _npc_number(key: str, value: float, default: float) -> float:
    """*value*, an NPC's float field as its mapping held it, as a ``float``.

    A config dataclass is not coerced, so ``spawn_s: "abc"`` would reach
    ``math.isfinite()``, whose ``TypeError`` names no key, and ``true`` would
    be read as 1.0.  Null is *default* (#2143); the rest is
    :func:`~.number_settings.number_setting`'s, the one check of a number
    setting (#2676): a bool (numpy's ``bool_`` included), a string, an array
    or anything ``float()`` refuses (a list) is refused, naming *key*
    (#2193), and so is an integer too big for a float (``10**400``), rather
    than with ``float()``'s ``OverflowError``.

    Raises:
        ValueError: naming *key* and the value.
    """
    if value is None:
        return default
    return number_setting(key, value)


@dataclass
class NpcVehicleConfig:
    """Configuration for a single NPC vehicle in a scenario."""

    #: Lanelet where the NPC is spawned.
    spawn_lanelet_id: int = MISSING

    #: Longitudinal offset along the lanelet centerline.
    spawn_s: float = 0.0

    #: CARLA vehicle blueprint ID: a ``vehicle.*`` one; null is this default.
    vehicle_type: str = "vehicle.mini.cooper"

    #: Initial speed in km/h applied after warm-up: finite, 0 or more.
    initial_speed_kmh: float = 0.0

    def __post_init__(self) -> None:
        """Refuse a ``spawn_lanelet_id`` left unset (:data:`MISSING`, which a
        plain dataclass does not enforce) or that is not a whole number
        (``abc``, ``1.5``, a bool; #1984), normalising a whole float to an
        int; a NaN or infinite ``spawn_s``; and an ``initial_speed_kmh`` that
        is not finite or is below zero (#1809), or either of them a bool, a
        string or anything else that is no number (#2193; a null one is the
        default, as elsewhere, #2143): a NaN pose fails far from the
        key behind it, a negative or NaN speed leaves the NPC still with no
        error and an infinite one breaks its physics; and a ``vehicle_type``
        that is no ``vehicle.*`` blueprint id (:func:`vehicle_type_setting`:
        not text, blank, a walker's; null is the default, #3880).  Each would
        otherwise fail the run in ``setup()``, once CARLA, the map and the ego
        are up.

        Raises:
            ValueError: naming the field.
        """
        # str(): the field holds the marker (a str) or a number; compared as
        # text, the check needs no isinstance of a field typed int.
        if str(self.spawn_lanelet_id) == MISSING:
            raise ValueError("spawn_lanelet_id is required: name the NPC's lanelet")
        self.spawn_lanelet_id = check_whole_number(
            "spawn_lanelet_id", self.spawn_lanelet_id
        )
        # Null is the default; a bool or a string is no number (#2193).
        self.spawn_s = _npc_number("spawn_s", self.spawn_s, 0.0)
        self.initial_speed_kmh = _npc_number(
            "initial_speed_kmh", self.initial_speed_kmh, 0.0
        )
        if not math.isfinite(self.spawn_s):
            raise ValueError(f"spawn_s must be finite, got {self.spawn_s}")
        # NaN fails `>= 0.0` as well.
        if not (
            math.isfinite(self.initial_speed_kmh) and self.initial_speed_kmh >= 0.0
        ):
            raise ValueError(
                "initial_speed_kmh must be finite and at least 0, "
                f"got {self.initial_speed_kmh}"
            )
        # Null is the default; anything else a vehicle.* blueprint id, which
        # the spawn would otherwise refuse once CARLA is up (#3880).
        self.vehicle_type = vehicle_type_setting(
            "vehicle_type", self.vehicle_type, "vehicle.mini.cooper"
        )


# ---------------------------------------------------------------------------
# External driver config (for ego.entity == "carla_driver")
# ---------------------------------------------------------------------------


@dataclass
class DriverCameraLensSpec:
    """The lens a camera's frames are drawn through, when not CARLA's pinhole.

    Mirrors :class:`~autoware_carla_scenario.driver.base.DriverCameraLens`; see that
    class for the meaning of each field.
    """

    model: str = "ftheta"
    principal_point: list[float] = field(default_factory=list)
    pixeldist_to_angle_poly: list[float] = field(default_factory=list)
    angle_to_pixeldist_poly: list[float] = field(default_factory=list)
    max_angle: float = 0.0
    linear_cde: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    reference_poly: str = "pixeldist_to_angle"


@dataclass
class DriverCameraSpec:
    """One camera streamed to the driver policy.

    ``logical_id`` is the name the policy looks the camera up by, so it must match what
    the policy expects.  Extrinsics are relative to the CARLA actor origin (the
    vehicle's centre), in CARLA's convention (x forward, y right, z up; angles in
    degrees), as :class:`~.driver.base.DriverCameraConfig`'s are.
    """

    logical_id: str = "camera_front_wide_120fov"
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
    #: The lens the frames are drawn through, e.g. a carla_canvas renderer's
    #: fisheye; ``null`` is CARLA's pinhole of ``fov``.
    lens: DriverCameraLensSpec | None = None


@dataclass
class DriverLidarSpec:
    """One LiDAR mounted on the ego, its sweeps sent to the driver policy.

    Mirrors :class:`~autoware_carla_scenario.driver.base.DriverLidarConfig`; see that
    class for the meaning of each field.  The mount uses CARLA's convention relative
    to the vehicle (x forward, y right, z up; angles in degrees), as for a camera.
    """

    logical_id: str = "lidar_top"
    channels: int = 64
    range_m: float = 100.0
    points_per_second: int = 1200000
    upper_fov_deg: float = 15.0
    lower_fov_deg: float = -25.0
    dropoff_general_rate: float = 0.0
    weather_noise: float = 1.0
    #: ``null`` takes the run's seed, mixed with ``logical_id``.
    noise_seed: int | None = None
    #: ``null`` takes ``server.fog_density_scale``, else 0.001 (#2499).
    fog_density_scale: float | None = None
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 2.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


@dataclass
class DriverActorSensorSpec:
    """One sensor on the ego whose view limits the road users a policy is told of.

    Mirrors :class:`~autoware_carla_scenario.driver.actor_visibility.ActorSensorConfig`;
    see that class for the meaning of each field.  It renders nothing.  The mount
    uses CARLA's convention relative to the vehicle (x forward, y right; yaw in
    degrees, positive turning right), as for a camera.
    """

    logical_id: str = "actor_sensor"
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 1.6
    yaw: float = 0.0
    horizontal_fov_deg: float = 360.0
    range_m: float = 100.0


@dataclass
class DriverLateralSpec:
    """The lateral control chain that steers the policy's plan (``driver.lateral``).

    Mirrors :class:`~autoware_carla_scenario.driver.autoware_lateral.LateralChainConfig`;
    see that class for the meaning of each field.  ``controller: pure_pursuit`` (the
    default) leaves the steering to :class:`DriverControlSpec`'s pure pursuit;
    ``controller: mpc`` puts Autoware's chain -- the TSO, the publish delay and the
    MPC lateral controller, with the X2's parameters by default -- between the plan
    and the steering, as tier4/OnePlanner's closed-loop replay does.
    """

    controller: str = "pure_pursuit"
    trajectory_optimizer: str = "tso"
    mpc_param_file: str = ""
    tso_param_file: str = ""
    wheelbase_m: float = 2.75
    publish_delay_s: float = 0.078
    localization_lag_s: float = 0.03
    ctrl_period_s: float = 0.03
    mpc_companion: bool = True
    tso_v0_from_ego: bool = True
    tso_upstream_semantics: bool = True
    tso_bounds: bool = True
    tso_t0_point: bool = True


@dataclass
class DriverControlSpec:
    """Gains for the controller that tracks the policy's plan.

    Mirrors :class:`~autoware_carla_scenario.driver.control.ControlConfig`; see that
    class for the meaning of each field (the ``pid`` longitudinal controller's carry
    the names of Autoware's ``autoware_pid_longitudinal_controller`` parameters).
    The angles are set in degrees (``max_steer_angle_deg``,
    ``yaw_rate_trim_limit_deg``), which read better, or in radians
    (``max_steer_angle_rad``, ``yaw_rate_trim_limit_rad``), not both: one
    angle set both ways is refused.  Each is ``None`` here, the controller's
    default (the server's full lock, 53 degrees on CARLA 1.0 and 56 on 0.10,
    and 25 degrees; the pitch limits, ``max_pitch_*`` and ``min_pitch_*``, 0.1 and
    -0.1 rad), so that an override of either one works (#2241).
    ``steer_exponent`` is ``None`` too, the server's (1 on CARLA 1.0, 2 on
    0.10; carla_release).
    """

    lookahead_gain_s: float = 0.6
    min_lookahead_m: float = 4.0
    max_lookahead_m: float = 20.0
    wheelbase_m: float = 2.8
    max_steer_angle_deg: Optional[float] = None
    max_steer_angle_rad: Optional[float] = None
    steer_exponent: Optional[float] = None
    max_steer_rate: Optional[float] = None
    yaw_rate_ki: float = 3.0
    yaw_rate_trim_limit_deg: Optional[float] = None
    yaw_rate_trim_limit_rad: Optional[float] = None
    yaw_rate_min_speed_mps: float = 1.0
    longitudinal_controller: str = "pid"
    velocity_smoothing_window: int = 8
    stopping_threshold: float = 0.3
    delay_compensation_time: float = 0.17
    enable_smooth_stop: bool = True
    enable_overshoot_emergency: bool = True
    enable_keep_stopped_until_steer_convergence: bool = True
    drive_state_stop_dist: float = 0.5
    drive_state_offset_stop_dist: float = 1.0
    stopping_state_stop_dist: float = 0.5
    stopped_state_entry_duration_time: float = 0.1
    stopped_state_entry_vel: float = 0.01
    stopped_state_entry_acc: float = 0.1
    emergency_state_overshoot_stop_dist: float = 1.5
    kp: float = 1.0
    ki: float = 0.1
    kd: float = 0.0
    max_out: float = 1.0
    min_out: float = -1.0
    max_p_effort: float = 1.0
    min_p_effort: float = -1.0
    max_i_effort: float = 0.3
    min_i_effort: float = -0.3
    max_d_effort: float = 0.0
    min_d_effort: float = 0.0
    lpf_vel_error_gain: float = 0.9
    enable_integration_at_low_speed: bool = False
    current_vel_threshold_pid_integration: float = 0.5
    time_threshold_before_pid_integration: float = 2.0
    ff_scale_min: float = 0.5
    ff_scale_max: float = 2.0
    enable_velocity_lookahead_feedback: bool = True
    velocity_lookahead_time: float = 1.0
    velocity_lookahead_blend_weight: float = 0.5
    enable_brake_keeping_before_stop: bool = False
    brake_keeping_acc: float = -0.2
    smooth_stop_max_strong_acc: float = -0.5
    smooth_stop_min_strong_acc: float = -0.8
    smooth_stop_weak_acc: float = -0.3
    smooth_stop_weak_stop_acc: float = -0.8
    smooth_stop_strong_stop_acc: float = -3.4
    smooth_stop_max_fast_vel: float = 0.5
    smooth_stop_min_running_vel: float = 0.01
    smooth_stop_min_running_acc: float = 0.01
    smooth_stop_weak_stop_time: float = 0.8
    smooth_stop_weak_stop_dist: float = -0.3
    smooth_stop_strong_stop_dist: float = -0.5
    stopped_vel: float = 0.0
    stopped_acc: float = -3.4
    emergency_vel: float = 0.0
    emergency_acc: float = -5.0
    emergency_jerk: float = -3.0
    lpf_acc_error_gain: float = 0.98
    acc_feedback_gain: float = 0.0
    max_acc: float = 3.0
    min_acc: float = -5.0
    max_jerk: float = 2.0
    min_jerk: float = -5.0
    max_acc_cmd_diff: float = 50.0
    ego_nearest_dist_threshold: float = 3.0
    ego_nearest_yaw_threshold: float = 1.046
    accel_lowpass_gain: float = 0.9
    enable_slope_compensation: bool = True
    lpf_pitch_gain: float = 0.8
    max_pitch_deg: Optional[float] = None
    max_pitch_rad: Optional[float] = None
    min_pitch_deg: Optional[float] = None
    min_pitch_rad: Optional[float] = None
    speed_kp: float = 1.0
    speed_ki: float = 0.1
    integral_limit: float = 3.0
    position_gain: float = 0.5
    max_position_correction_mps: float = 6.0
    speed_preview_s: float = 1.0
    stop_distance_m: float = 0.5
    throttle_deadband: float = 0.3
    standstill_speed_mps: float = 0.5
    stop_brake: float = 0.6
    hold_speed_mps: float = 0.1


@dataclass
class DriverConfig:
    """Connection settings for an external driver policy.

    Only used when ``ego.entity`` is ``"carla_driver"``.  The policy serves
    ``egodriver.EgodriverService`` at :attr:`address`: from this process when
    :attr:`policy` names it, or as a process of its own -- for example
    ``carla-driver-interface serve --policy route_follower --port 50051``.
    """

    #: ``host:port`` of the policy's gRPC server.
    address: str = "localhost:50051"

    #: A policy the run serves itself, in its own process, instead of dialling
    #: :attr:`address` -- ``route_follower``, or ``package.module:Class`` -- or
    #: ``None`` to dial a policy already serving there.
    policy: str | None = None

    #: A YAML file of the keyword arguments :attr:`policy` is built with, or
    #: ``None`` for none.  See :attr:`DriverClientConfig.policy_settings`.
    policy_settings: str | None = None

    #: How the run reaches the policy: ``tcp`` (the default), ``unix`` (a Unix
    #: socket), or ``direct`` (in-process calls carrying the same serialized
    #: alpasim messages; needs :attr:`policy`).  See
    #: :attr:`DriverClientConfig.transport`.
    transport: str = "tcp"

    #: Follow a trajectory, or apply the policy's T4Scene control to CARLA's
    #: Ackermann controller. The default keeps the existing trajectory follower.
    output_mode: str = "trajectory"

    #: Use the single CARLA decision RPC for a T4Scene trajectory policy.
    carla_protocol: bool = False

    #: Per-RPC deadline in seconds.
    timeout_s: float = 60.0

    #: Interval between policy decisions, or control decisions when planning
    #: has its own cadence. A positive multiple of the simulation tick.
    policy_timestep_s: float = 0.1

    #: An independent plan cadence in T4Scene control mode. Both rates start
    #: at the first live observation and share the same CARLA RPC.
    planning_timestep_s: float | None = None

    #: JPEG quality (1-100) for streamed camera frames.
    image_quality: int = 90

    #: Seconds of run-up onto the scenario's first frame, every vehicle and
    #: pedestrian carried onto its first-frame pose at its initial speed and the
    #: policy planning but not driving, so a policy that reads a history starts
    #: with one.  0 starts the policy cold.
    warmup_s: float = 0.0

    #: How far ahead the submitted route extends, in metres, from level with
    #: the rig out to and including this (80 m at 2 m: 41 points).
    route_horizon_m: float = 80.0

    #: Spacing between route waypoints, in metres, out to and including
    #: ``route_horizon_m``.
    route_resolution_m: float = 2.0

    #: Offset from the CARLA actor origin back to the rig origin, in metres.
    #: ``null`` derives it from the vehicle's wheels, else its box.
    rear_axle_offset_m: float | None = None

    #: Whether to also submit the route as the reference ("recorded")
    #: ground-truth trajectory via ``submit_recording_ground_truth``.
    send_ground_truth: bool = False

    #: Whether to send CARLA ground truth (traffic light, other vehicles, speed
    #: limit) in ``DriveRequest.renderer_data``.  A policy that reasons about
    #: any of those reads them from there; without it, it sees an empty world
    #: and says nothing about the omission.
    send_renderer_data: bool = True

    #: Whether that payload includes the other vehicles, pedestrians and props.
    send_actor_ground_truth: bool = True

    #: How far down its own lane the ego looks for the light governing it.
    #: 0 falls back to CARLA's ``is_at_traffic_light()``, which only reports a
    #: light once the ego is already at the line.
    traffic_light_sight_distance_m: float = 60.0

    #: Radius within which other vehicles, pedestrians and props are reported
    #: to the policy.  A policy this run serves is told the range (with
    #: ``actor_sensors``, the longest forward sensor's, capped by it).
    actor_horizon_m: float = 300.0

    #: Sensors on the ego whose view limits the road users reported to the
    #: policy: one within the horizon is reported only when one of them sees
    #: it.  Empty reports every one within the horizon.
    actor_sensors: list[DriverActorSensorSpec] = field(default_factory=list)

    #: Whether a road user hidden behind another from every sensor of
    #: ``actor_sensors`` goes unreported: road users and props hide one
    #: another by their footprints, and the map's static background (a content
    #: pack's point cloud map), where it has one, hides them too.
    actor_occlusion: bool = False

    #: Seed handed to the policy in ``start_session``; ``null`` hands it the
    #: run's seed (the config's ``seed``).
    random_seed: int | None = None

    #: Cameras streamed to the policy.
    cameras: list[DriverCameraSpec] = field(
        default_factory=lambda: [DriverCameraSpec()]
    )

    #: LiDARs mounted on the ego, their sweeps sent in ``renderer_data``.  None by
    #: default: a sweep is megabytes per policy step and most policies read none.
    lidars: list[DriverLidarSpec] = field(default_factory=list)

    #: Where the world's map is written at scenario start, as
    #: ``<map_dir>/<map_id>/``, for the policy to read from its own copy; every
    #: light is then sent with where to stop for it.  ``null`` (the default)
    #: writes it to the user's cache
    #: (``~/.cache/autoware_carla_scenario/driver_maps``), ``false`` writes no
    #: map and sends no lights.  See :attr:`DriverClientConfig.map_dir`.
    map_dir: str | bool | None = None

    #: The formats to write, by roadgen exporter name.
    map_formats: list[str] = field(default_factory=lambda: ["lanelet2"])

    #: A local Lanelet2 (``.osm``) file written into the map set as it is,
    #: instead of the one roadgen converts from the world's OpenDRIVE.  ``null``
    #: converts it with roadgen.  Needs a map (``map_dir`` not false).  It carries no roadgen
    #: trace, so stop lines resolved against it name no lanelets.
    lanelet2_path: str | None = None

    #: Whether every drive also carries the run so far as a T4Scene, the scene
    #: exchange format of tier4/T4Scene (docs/t4_scene.md).  Needs a map
    #: (:attr:`map_dir` not false) and :attr:`send_renderer_data`.  See
    #: :attr:`DriverClientConfig.t4_scene`.
    t4_scene: bool = False

    #: How far back a scene reaches, in seconds, the current row aside: a
    #: multiple of the 0.1 s between its rows.
    t4_scene_history_s: float = 3.0

    #: The ego's wheel base in the scenes' ego shape; ``null`` leaves it out.
    t4_scene_wheel_base_m: float | None = None

    #: The scenes' goal: ``scenario`` (where the scenario routes the ego) or
    #: ``road_ahead`` (the far end of the road ahead the policy is sent).
    t4_scene_goal: str = "scenario"

    #: The scenes' map: ``run`` (the run's Lanelet2 map) or ``map_set``
    #: (:attr:`map_dir`'s).
    t4_scene_map: str = "run"

    #: Whether the scenes also carry the cameras' images, uncompressed, on
    #: the current row.  See :attr:`DriverClientConfig.t4_scene_cameras`.
    t4_scene_cameras: bool = False

    #: A stack serving the policy's world (splatsim, say) that pulls the
    #: scenario's mission over the AutowareBridge and reports when it is ready;
    #: the policy starts only then.  ``null`` runs the policy alone.  A mapping
    #: takes :class:`~autoware_carla_scenario.AutowareBridgeConfig`'s fields,
    #: e.g. ``{address: "0.0.0.0:50052", ready_timeout_ticks: 1200}``, which
    #: the run checks when it builds the entity (docs/driver_interface.md).
    bridge: Optional[Dict[str, Any]] = None

    #: Trajectory-following gains.
    control: DriverControlSpec = field(default_factory=DriverControlSpec)

    #: The lateral control chain (pure pursuit, or Autoware's TSO and MPC).
    lateral: DriverLateralSpec = field(default_factory=DriverLateralSpec)


# ---------------------------------------------------------------------------
# Sweep config (for lanelet-constraint sweeper)
# ---------------------------------------------------------------------------


@dataclass
class SweepConfig:
    """Optional sweep section for lanelet-constraint-based multirun.

    ``constraints`` maps a target key (e.g. ``ego.spawn_lanelet_id``) to a
    list of constraint dicts; it holds one key, the parameter swept (a
    second is refused when the sweep is expanded).  ``bindings`` maps a target key
    (e.g. ``ego.spawn_s``) to a binding dict that auto-derives the value.
    ``constraints`` may also map scalar parameters to the one distribution
    each is drawn from (``type: uniform`` or ``type: normal``), drawn
    ``samples`` times for each case, from ``seed`` (else the run's), and
    conditioned on ``relations`` between them (solved with Z3) -- or to the
    list of values each takes (``type: values``), every combination of
    which is a case (a grid, with ``derived`` keys, ``defaults`` and case
    ``tags``: :mod:`autoware_carla_scenario.sweeper.grid`).
    ``odd_sample`` draws the settings of each case from the ODD.  ``exclude``
    maps a key to the values a case may not end with on it, once its bindings
    are applied.
    """

    constraints: dict[str, Any] = field(default_factory=dict)
    bindings: dict[str, Any] = field(default_factory=dict)
    #: Key -> values a case is dropped for holding there after its bindings:
    #: ``ego.spawn_lanelet_id: ${map.no_3d_model_lanelet_ids}`` keeps the
    #: lanelet a ``stop_line_offset`` walks the spawn back onto off a lanelet
    #: CARLA does not draw, which a constraint on the pick cannot see.
    exclude: dict[str, Any] = field(default_factory=dict)

    #: Hard timeout (seconds) per job.  If a single scenario run exceeds
    #: this duration (e.g. CARLA hangs), it is forcefully interrupted and
    #: the sweep continues with the next lanelet.  0 disables the timeout;
    #: ``null`` means the default (120).  Whole seconds, at most 2**31 - 1: a
    #: fraction, a negative value, NaN, infinity, a larger value or text
    #: (``'900'``) is refused (exit 2) before any case runs.  The lanelet
    #: sweeper's alone: a ``--multirun`` batch, which has none, warns that it
    #: does not apply it (#3386).
    job_timeout_seconds: int = 120

    #: 1-indexed job number to resume from.  Jobs before this index are
    #: skipped.  0 (default) or ``null`` means execute all jobs from the
    #: beginning.  A whole number: a bool, a float, a string or a negative
    #: value is refused (exit 2) before any case runs.  ``--resume-from N``
    #: (``SWEEP_RESUME_FROM``) wins over it.  The lanelet sweeper's alone: a
    #: ``--multirun`` batch refuses it unless ``null`` or 0, and resumes with
    #: ``--resume-from N``, which counts cases across the whole batch (#3386).
    resume_from: int = 0

    #: Concrete cases drawn from the ODD (``docs/odd.md``, "Sampling
    #: scenarios from the ODD"): ``count``, ``seed``, ``strategy``
    #: (``uniform`` or ``coverage``), ``odd``, ``coverage_from``, ``knobs``,
    #: and ``flaky`` (a flaky search learning from ``coverage_from``'s runs).
    #: ``None`` (null) draws nothing; ``{}`` draws with every field at its
    #: default, as ``{count: null}`` does (#3827).
    odd_sample: dict[str, Any] | None = None

    #: How many times each case runs, each time with values of its own drawn
    #: from the distributions in ``constraints`` (``type: uniform`` or
    #: ``type: normal``; :mod:`autoware_carla_scenario.sweeper.distributions`).
    #: A whole number >= 1.
    samples: int = 1

    #: Relations between the parameters drawn from distributions, each an
    #: expression such as ``"ego.initial_speed_kmh > scenario.lead_speed_kmh
    #: + 5"``: each case's values are drawn conditioned on them, solved with
    #: the SMT solver Z3 (:mod:`autoware_carla_scenario.sweeper.relations`).
    relations: list[str] = field(default_factory=list)

    #: The seed the distributions draw from; ``None`` takes the run's
    #: ``seed``.  Setting it draws other values without moving the run's
    #: other randomness (the traffic, the pedestrians).  A whole number from 0
    #: to 2**31 - 1.
    seed: int | None = None

    #: Keys set per case from an expression (the relations' grammar) over
    #: the enumerated (``type: values``) keys, earlier derived keys,
    #: ``defaults`` and the config: ``{scenario.params.gvt_speed_kmh:
    #: "scenario.params.vut_speed_kmh / 2"}``
    #: (:mod:`autoware_carla_scenario.sweeper.grid`).
    derived: dict[str, Any] = field(default_factory=dict)

    #: The value of a key that neither a case nor the config holds, for
    #: ``derived``, ``tags``, ``relations`` and a route search's expressions
    #: to read: an exported document's parameter defaults.
    defaults: dict[str, Any] = field(default_factory=dict)

    #: Tag name -> a condition (the relations' grammar); every case carries
    #: the tags that hold for it as ``scenario.case_tags``.
    tags: dict[str, Any] = field(default_factory=dict)

    #: Keep only the cases carrying at least one of these tags; empty keeps
    #: them all.
    case_tags_filter: list[str] = field(default_factory=list)

    #: Keep only the case at this (0-based) index of the expansion; ``None``
    #: keeps them all.  ``++sweep.case_index=0`` on a batch runs each scenario
    #: on its first case.  A whole number >= 0 (``3`` or ``"3"``): a bool, a
    #: fraction such as ``1.9`` or another string is refused, naming the key.
    case_index: int | None = None
