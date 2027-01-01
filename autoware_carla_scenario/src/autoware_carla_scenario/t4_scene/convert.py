"""A run's trajectory log as a T4Scene (docs/t4_scene.md).

The trajectory log (``{stem}.trajectory.jsonl``, docs/trajectory_log.md) holds
every vehicle, walker and traffic light of the run, tick by tick, in CARLA's
world frame.  This module reads it back -- no CARLA, no run -- and writes it as
a Scene with the official T4Scene SDK. It includes the ego's poses and motion, every other
road user near it as a box, and the lights' states on the lanelets they
govern, on one uniform time grid, in Autoware's ``map`` frame, with the
Lanelet2 map the run was on as a separate ``MapResource``.  The route follows the live observations or the recorded route changes.
Only a log without either uses the path driven on the map.

The ego's velocity is its ``base_link``'s, like its pose: the actor origin's
the log records plus the lever arm ``w x r`` of its angular velocity, which
the log records from version 2's ``angular_velocity`` field (a log written
before it keeps the origin's velocity, and has no angular velocity to write).
What the log does not hold is left out, not invented: the ego's acceleration
and steering, the route it was given (the scene's is the one it drove) and a
goal; a vehicle's
class beyond ``vehicle``, but for CARLA's bicycles (the log has its blueprint,
not its ``base_type``);
a light's bulbs beyond its one round lamp's colour.
A tick the log does not have (it skips a tick without road users) is a row
whose ego, objects and lights are unavailable, never an interpolated one.
The LiDAR sweeps and camera images are not in the log either: they are read,
when asked for, from the run's T4 dataset (:mod:`.sensors`).
A value the log holds as null -- not finite, as CARLA may report one -- is
unknown, never written as available (docs/t4_scene.md, "Unknown values").
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np
import numpy.typing as npt
import orjson
from t4scene.protobuf import common_pb2 as common
from t4scene.protobuf import control_outputs_pb2, planning_output_pb2
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.protobuf.arrays import array_from_proto

from ..atomic_file import write_bytes_atomically
from ..constants import FIXED_DELTA_SECONDS, tick_multiple
from ..regular_file import open_regular
from ..perception_fault import PerceivedCategory, PerceptionFault, t4_label
from ..rerun import TRAJECTORY_SUFFIX
from ..run_results.comparison import record_verdict
from ..run_outputs import (
    T4SCENE_MAP_SUFFIX,
    T4SCENE_SUFFIX,
    T4SCENE_PLANNING_SUFFIX,
    T4SCENE_CONTROL_SUFFIX,
)
from ..utils.clearance import HIDDEN_BELOW_M
from ..utils.light_lanes import LightLanes, elements_ahead, light_lanes, signal_stops
from ..utils.traffic_light import owned_by_another_element
from .arrays import numeric_array as _array

# The contract's codes and the reading of a nullable number are
# t4_scene.codes'.
from .codes import ARROW_COLOR as _ARROW_COLOR
from .codes import ARROW_SHAPES as _ARROW_SHAPES
from .codes import BICYCLE as _BICYCLE  # noqa: F401
from .codes import CIRCLE as _CIRCLE
from .codes import COLORS as _COLORS
from .codes import PEDESTRIAN as _PEDESTRIAN  # noqa: F401
from .codes import STATUS_OFF as _STATUS_OFF  # noqa: F401
from .codes import STATUS_ON as _STATUS_ON
from .codes import STATUS_UNKNOWN as _STATUS_UNKNOWN
from .codes import STATUSES as _STATUSES
from .codes import TURN_INDICATORS as _TURN_INDICATORS
from .codes import VEHICLE as _VEHICLE  # noqa: F401
from .codes import nullable_float as _nullable  # noqa: F401
from .codes import nullable_xyz as _xyz
from .codes import object_label as _label
from .frames import FLIP_Y as _FLIP_Y

# The check of a rear-axle offset is frames's (#1697); live and
# __main__ import it from here.
from .frames import checked_rear_axle_offset as checked_rear_axle_offset
from .frames import map_angles, map_positions
from .frames import quaternions as _quaternions
from .frames import rotations as _rotations
from .grid import (
    checked_max_distance,
    checked_step,
    indicator_at,
    is_ego,
    on_scene,
    scene_stem,
    sensor_rows,
)
from .map_resource import map_resource
from .route import RouteGraph
from .decisions import Decisions

__all__ = [
    "LOG_SUFFIX",
    "MAP_SUFFIX",
    "SCENE_SUFFIX",
    "T4SceneExport",
    "trajectory_log_to_t4_scene",
    "write_t4_scene",
]

logger = logging.getLogger(__name__)

#: The suffix of a trajectory log; the run's stem is the file name without it.
LOG_SUFFIX = TRAJECTORY_SUFFIX
#: The T4Scene written for ``{stem}.trajectory.jsonl``: ``{stem}.t4scene.pb``
#: (run_outputs's suffix, #1713).
SCENE_SUFFIX = T4SCENE_SUFFIX
#: Its map, the ``MapResource`` the scene's ``MapReference`` names.
MAP_SUFFIX = T4SCENE_MAP_SUFFIX

#: The ego's ``base_link`` points closer than this to the last one kept are
#: passed over before its route is walked: a stop would pile them up, and
#: :meth:`RouteGraph.match` takes a point's heading from its neighbours.
_ROUTE_SPACING_M = 1.0

_TICK_NS = round(FIXED_DELTA_SECONDS * 1e9)
#: The reflection ``_FLIP_Y`` (t4_scene.frames) of an *axial* vector (an
#: angular velocity): ``x`` and ``z`` flip, as
#: ``driver.observation._to_local_axial`` turns one (the driver package, gRPC
#: and all, is not imported for it; a test keeps the two equal).
_FLIP_AXIAL = np.array([-1.0, 1.0, -1.0])
_NO_STATES = np.zeros((0, 10))
#: A road user no fault touches: seen, as it is.
_SEEN = PerceptionFault()


def _finite_rows(values: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Which rows of the (N, K) *values* are finite throughout."""
    # The ufunc's reduce, which ndarray.all() is: numpy < 2.3 types all()
    # along an axis as a bool or an array.
    return np.logical_and.reduce(np.isfinite(values), axis=1)


@dataclass(frozen=True)
class T4SceneExport:
    """One recorded Scene with its optional map and original driver decisions."""

    scene: pb.T4Scene
    map_resource: Optional[pb.MapResource]
    planning_outputs: Optional[planning_output_pb2.PlanningOutputs] = None
    control_outputs: Optional[control_outputs_pb2.ControlOutputs] = None


class _Actor(NamedTuple):
    """An ``actor`` record: what the log says once about a vehicle or walker."""

    type_id: str
    role: str
    extent: tuple[float, float, float]
    center: tuple[float, float, float]


@dataclass
class _Log:
    """What the conversion uses of a trajectory log: its records, and the
    ticks on the scene's grid -- the others only carry the lights' changes."""

    world: dict[str, Any] = field(default_factory=dict)
    map: Optional[dict[str, Any]] = None
    lights: list[dict[str, Any]] = field(default_factory=list)
    actors: dict[int, _Actor] = field(default_factory=dict)
    #: Each grid frame the log has a tick on: its ``actors`` as an (N, 10)
    #: array, and every light's state then.
    rows: dict[int, tuple[npt.NDArray[np.float64], dict[int, str]]] = field(
        default_factory=dict
    )
    #: What the rows' times count from: the first tick's frame; for a live
    #: log, the run's clock's first frame, which may have no row.
    first_frame: int = -1
    last_frame: int = -1
    #: The frame an entity spawned hidden was put on its place, by actor id.
    spawned: dict[int, int] = field(default_factory=dict)
    #: The frame an entity was taken out, by actor id.
    despawned: dict[int, int] = field(default_factory=dict)
    #: Each grid frame's egos' angular velocities (CARLA's axes, deg/s), by
    #: actor id: the ticks' ``angular_velocity``, absent from an older log.
    angular_velocities: dict[int, dict[int, tuple[float, float, float]]] = field(
        default_factory=dict
    )
    #: Where an ego's rear axle is along its x axis, by actor id (``rear_axle``).
    rear_axles: dict[int, float] = field(default_factory=dict)
    #: Each vehicle's turn indicators as they changed, by actor id: the
    #: frames, in order, and the state from each (``turn_indicators``).
    turn_indicators: dict[int, tuple[list[int], list[str]]] = field(
        default_factory=dict
    )
    result: Optional[dict[str, Any]] = None
    #: What the run was asked to run (``run``: its seed and scenario hash),
    #: absent from an older log.
    run: Optional[dict[str, Any]] = None
    #: The ego's routes to its goal as they changed (``route``): the frame
    #: each was written on and its lanelets, in order; absent from an older log.
    routes: list[tuple[int, list[int]]] = field(default_factory=list)
    decisions: Decisions = field(default_factory=Decisions)
    #: Ticks between the scene's rows: only the ticks on that grid are kept.
    step_frames: int = 1
    tick_ns: int = _TICK_NS
    #: Every light's state as of the last tick fed, folded from the deltas.
    current_lights: dict[int, str] = field(default_factory=dict)
    #: The arrows lit green as of the last tick fed, by light, the lit ones
    #: only (``light_arrows``, absent from an older log).
    current_arrows: dict[int, tuple[str, ...]] = field(default_factory=dict)
    #: Each grid frame's lit arrows, as :attr:`current_arrows` was then.
    arrows: dict[int, dict[int, tuple[str, ...]]] = field(default_factory=dict)
    #: How a road user was reported to the policy on a grid frame, where a
    #: ``PerceptionFaultInjectionAction`` had it differ, by frame and actor
    #: id: only a live scene's (:mod:`~autoware_carla_scenario.t4_scene.live`).
    faults: dict[int, dict[int, PerceptionFault]] = field(default_factory=dict)
    #: The road users ``driver.actor_sensors`` (and ``driver.actor_occlusion``)
    #: had the policy not see on a grid frame, by frame: their ids, left out
    #: of the row as an invisible fault's are.  Only a live scene's, and only
    #: with sensors (#3534).
    unseen: dict[int, frozenset[int]] = field(default_factory=dict)

    def feed(self, record: Mapping[str, Any]) -> None:
        """Take one trajectory-log record, as the log holds it, in order."""
        kind = record.get("type")
        if kind == "tick":
            frame = int(record["frame"])
            if self.first_frame < 0:
                self.first_frame = frame
            self.last_frame = frame
            # Light states are deltas: fold every tick's in, grid or not,
            # into a new dict, so the rows share one until a light changes.
            changes = record.get("lights")
            if changes:
                self.current_lights = {
                    **self.current_lights,
                    **{int(i): str(v) for i, v in changes.items()},
                }
            arrow_changes = record.get("light_arrows")
            if arrow_changes:
                arrows = dict(self.current_arrows)
                for i, lit in arrow_changes.items():
                    if lit:
                        arrows[int(i)] = tuple(str(a) for a in lit)
                    else:
                        arrows.pop(int(i), None)
                self.current_arrows = arrows
            if (frame - self.first_frame) % self.step_frames == 0:
                # A null element is unknown: NumPy reads it as NaN, which the
                # rows leave out (_fill_ego, _fill_annotations).
                states = np.asarray(record["actors"], dtype=np.float64).reshape(-1, 10)
                self.rows[frame] = (states, self.current_lights)
                if self.current_arrows:
                    self.arrows[frame] = self.current_arrows
                angular = record.get("angular_velocity")
                if angular:
                    self.angular_velocities[frame] = {
                        int(i): _xyz(w) for i, w in angular.items()
                    }
        elif kind == "actor":
            self.actors[int(record["id"])] = _Actor(
                type_id=str(record["type_id"]),
                role=str(record.get("role") or ""),
                extent=_xyz(record["extent"]),
                center=_xyz(record.get("center") or (0.0, 0.0, 0.0)),
            )
        elif kind == "rear_axle":
            actor_id = int(record["id"])
            self.rear_axles[actor_id] = checked_rear_axle_offset(
                record["offset"], f"the rear_axle record of actor {actor_id}: offset"
            )
        elif kind == "turn_indicators":
            for actor_id, state in record["states"].items():
                changes = self.turn_indicators.setdefault(int(actor_id), ([], []))
                changes[0].append(int(record["frame"]))
                changes[1].append(str(state))
        elif kind == "world":
            self.world = dict(record)
            if "fixed_delta_seconds" in record:
                self.tick_ns = (
                    tick_multiple(
                        float(record["fixed_delta_seconds"]),
                        "fixed_delta_seconds",
                        1e-6,
                    )
                    * 1000
                )
        elif kind == "map":
            self.map = dict(record)
        elif kind == "traffic_light":
            self.lights.append(dict(record))
        elif kind == "spawn" and record.get("id") is not None:
            self.spawned.setdefault(int(record["id"]), int(record["frame"]))
        elif kind == "despawn" and record.get("id") is not None:
            self.despawned.setdefault(int(record["id"]), int(record["frame"]))
        elif kind == "result":
            self.result = dict(record)
        elif kind == "run":
            self.run = dict(record)
        elif kind == "driver_scene":
            self.decisions.observations[int(record["frame"])] = record
        elif kind == "control":
            if record["frame"] != self.last_frame:
                raise ValueError(
                    "recorded control frame does not match the current tick"
                )
            actor = record.get("actor")
            if actor is not None and (
                actor not in self.actors or not is_ego(self.actors[actor].role)
            ):
                raise ValueError("recorded control does not belong to the ego")
            self.decisions.add_control(record)
        elif kind == "route":
            self.routes.append(
                (int(record["frame"]), [int(i) for i in record["lanelet_ids"]])
            )

    def forget_before(self, frame: int) -> None:
        """Drop the rows before *frame*: a live log keeps only a window."""
        for old in [f for f in self.rows if f < frame]:
            del self.rows[old]
            self.angular_velocities.pop(old, None)
            self.arrows.pop(old, None)
            self.faults.pop(old, None)
            self.unseen.pop(old, None)

    def states(self, frame: int) -> npt.NDArray[np.float64]:
        """The (N, 10) actor states of the tick on *frame*; none without one."""
        return self.rows[frame][0] if frame in self.rows else _NO_STATES

    def on_scene(self, actor_id: int, frame: int) -> bool:
        """Whether a road user is on the scene at *frame*, not parked out of
        sight before its ``SpawnAction``'s frame or gone after its
        ``DespawnAction``'s (:func:`~.grid.on_scene`)."""
        return on_scene(self.spawned.get(actor_id), self.despawned.get(actor_id), frame)

    def present(
        self, states: npt.NDArray[np.float64], frame: int
    ) -> npt.NDArray[np.bool_]:
        """Which of the (N, 10) actor *states* of the tick on *frame* are road
        users on the scene: recorded, not parked out of sight by a spawn or
        despawn (:meth:`on_scene`) and not under the map -- a trajectory
        entity's hiding records no despawn."""
        return np.array(
            [
                int(state[0]) in self.actors
                and self.on_scene(int(state[0]), frame)
                and state[3] >= HIDDEN_BELOW_M
                for state in states
            ],
            dtype=bool,
        ).reshape(-1)


def _read_log(path: Path, *, step_s: float) -> _Log:
    """Read the log at *path* a record at a time.

    The last line of the file that holds anything is a killed run's tick cut
    off mid-line when it is not JSON (``TrajectoryRecorder``: a killed run
    loses at most the tick being written): it is logged and left out, and
    every complete record before it is kept. A line that is not JSON with any
    line after it, and a record that cannot be used wherever it is, are
    refused with the file and line number.
    """
    step_s = checked_step(step_s, tick_s=None)
    log = _Log()
    # A line that is not JSON, refused only once a line follows it.
    cut: Optional[tuple[int, str]] = None
    # Only a regular file is opened: a FIFO named as a log blocked until a
    # writer came (#3604).
    with open_regular(path) as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            if cut is not None:
                raise ValueError(f"{path}:{cut[0]}: not a JSON line ({cut[1]})")
            try:
                record = orjson.loads(line)
            except orjson.JSONDecodeError as error:
                cut = (number, str(error))
                continue
            try:
                # A world record sets the tick before the first sample. Legacy
                # logs without this metadata keep the default world clock.
                if log.first_frame < 0 and record.get("type") == "tick":
                    log.step_frames = tick_multiple(step_s, "step_s", log.tick_ns / 1e9)
                log.feed(record)
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                # A map that is not an object (``"lights": []``).
                AttributeError,
                # A number too large for a float.
                OverflowError,
            ) as error:
                # A KeyError's message is the bare key: say what it is.
                message = (
                    f"missing field {error}" if isinstance(error, KeyError) else error
                )
                raise ValueError(f"{path}:{number}: {message}") from error
    if cut is not None:
        logger.warning(
            "%s:%d: the last line is not JSON (%s), a tick cut off when the run "
            "was killed: converting the records before it",
            path,
            cut[0],
            cut[1],
        )
    if log.first_frame < 0:
        raise ValueError(f"{path} has no tick: there is nothing to convert")
    return log


@dataclass(frozen=True)
class _MapFrame:
    """CARLA's world frame to Autoware's ``map`` frame (docs/trajectory_log.md,
    ``coordinate.transform.to_map_frame``): ``y`` flips and the map's offsets
    are added; ``roll`` keeps its sign, ``pitch`` and ``yaw`` flip."""

    offset: npt.NDArray[np.float64]

    @classmethod
    def of(cls, record: Optional[Mapping[str, Any]]) -> _MapFrame:
        mgrs = (record or {}).get("mgrs_offset") or (0.0, 0.0)
        z = float((record or {}).get("z_offset") or 0.0)
        return cls(np.array([float(mgrs[0]), float(mgrs[1]), z]))

    def positions(self, xyz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """(N, 3) CARLA locations as map-frame positions
        (:func:`t4_scene.frames.map_positions`)."""
        return map_positions(xyz, self.offset)

    @staticmethod
    def angles(rpy_deg: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """(N, 3) CARLA rotations (roll, pitch, yaw; degrees) as map-frame
        Euler angles (radians) (:func:`t4_scene.frames.map_angles`)."""
        return map_angles(rpy_deg)


def box_poses(
    frame: _MapFrame, states: npt.NDArray[np.float64], actors: Sequence[_Actor]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The map-frame box centres (N, 3), headings (N,; radians, from x
    counterclockwise) and roll/pitch/yaw angles (N, 3) of the (N, 10) actor
    *states* of *actors*: each origin plus its box's ``center``, turned with
    it."""
    angles = frame.angles(states[:, 4:7])
    turned = _rotations(angles)
    # The box's centre is given in CARLA's (left-handed) actor frame.
    centres = np.array([a.center for a in actors]).reshape(-1, 3) * _FLIP_Y
    positions = frame.positions(states[:, 1:4]) + np.einsum(
        "nij,nj->ni", turned, centres
    )
    return positions, np.arctan2(turned[:, 1, 0], turned[:, 0, 0]), angles


def _register_in_map_frame(target: Any) -> None:
    """Register *target*'s axes (a ``T4Scene``'s or a ``MapReference``'s) as
    the world's: the scene's poses and the map's points are both in Autoware's
    ``map`` frame, which is the frame the two are registered in.  A
    ``MapReference`` also carries the planar registration, ``global_origin``;
    a ``T4Scene`` has only the 3D one."""
    if isinstance(target, pb.MapReference):
        target.global_origin.CopyFrom(common.Pose2D(cos_yaw=1.0))
    target.global_origin_3d.CopyFrom(
        common.RigidTransform3D(
            rotation=common.Matrix3x3(m00=1.0, m11=1.0, m22=1.0),
            translation=common.Vector3(),
        )
    )


class _Map(NamedTuple):
    """A run's map, ready for its scenes: the resource, the source file's
    SHA-256, the OpenDRIVE signals its traffic lights switch and the lanelets
    a light's stop waypoint is looked up on."""

    resource: pb.MapResource
    digest: str
    #: The OpenDRIVE signals each traffic light regulatory element switches,
    #: by the controller named after it (``Controller_TL_{id}``, the
    #: Lanelet2-to-OpenDRIVE convention ``TrafficSignalAction`` follows);
    #: empty without an OpenDRIVE file or such controllers.
    signals: Mapping[int, tuple[str, ...]]
    lanes: LightLanes
    #: Where each OpenDRIVE signal stops its lanes, CARLA's frame
    #: (:func:`~..utils.light_lanes.signal_stops`); empty without an
    #: OpenDRIVE file.  A light is matched by these before its stop waypoints.
    stops: Mapping[str, tuple[tuple[float, float, float], ...]] = {}
    #: The elements whose controllers control each OpenDRIVE signal
    #: (:func:`~..utils.traffic_light.signal_elements`); empty without an
    #: OpenDRIVE file or such controllers.  The lanes match a light whose
    #: signal is listed here to these elements alone (#4346).
    owners: Mapping[str, frozenset[str]] = {}
    #: The drivable lanelets' graph a live scene's route is walked on
    #: (:meth:`RouteGraph.match`); ``None`` where the map was not read for one.
    route: Optional[RouteGraph] = None


@functools.lru_cache(maxsize=4)
def _read_map(
    lanelet2_path: Path,
    xodr_path: Optional[Path],
    projector_type: Optional[str],
    _mtimes: tuple[int, Optional[int]],
) -> _Map:
    """A map as the run read it, encoded once however many logs ran on it
    (``_mtimes`` ties the cache to the two files' contents)."""
    from ..sweeper.map_loader import load_lanelet2_map  # noqa: PLC0415

    lanelet_map = load_lanelet2_map(lanelet2_path, xodr_path, projector_type)
    digest = hashlib.sha256(lanelet2_path.read_bytes()).hexdigest()
    network = None
    if xodr_path is not None:
        from ..maps.road_network import open_road_network  # noqa: PLC0415

        network = open_road_network(xodr_path)
    loaded = map_of(lanelet_map, digest, network)
    # Last: the graph moves the map's points, which this map is read for alone.
    return loaded._replace(route=RouteGraph.of(lanelet_map))


def map_of(lanelet_map: Any, digest: str, network: Any = None) -> _Map:
    """A loaded Lanelet2 map, ready for scenes: its resource, its lanelets as
    a light's stop waypoint is looked up on, and -- with the OpenDRIVE
    *network* -- the signals each traffic light regulatory element's
    controller switches and where each signal stops its lanes.  *digest*
    names its source."""
    lanes = light_lanes(lanelet_map)
    signals: dict[int, tuple[str, ...]] = {}
    owners: dict[str, frozenset[str]] = {}
    if network is not None:
        from ..utils.traffic_light import (  # noqa: PLC0415
            get_signal_ids_for_controller,
            lanelet2_traffic_light_id_to_opendrive_controller_id,
            signal_elements,
        )

        owners = signal_elements(network)

        # Every element a lanelet carries, once: those are the lights' ids.
        for element_id in {i for ids in lanes.elements.values() for i in ids}:
            controller = lanelet2_traffic_light_id_to_opendrive_controller_id(
                network, element_id
            )
            if controller is not None:
                signals[element_id] = tuple(
                    get_signal_ids_for_controller(network, controller)
                )
    stops = signal_stops(network) if network is not None else {}
    return _Map(map_resource(lanelet_map), digest, signals, lanes, stops, owners=owners)


def _local_map(log: _Log, lanelet2_path: Path) -> Optional[_Map]:
    """A Lanelet2 map in the run's local frame (``local_x``/``local_y``), on
    the scenes' ``map`` frame; ``None`` -- the run's own map then -- when that
    frame is offset from the local one."""
    from ..coordinate.projection import LOCAL_XY  # noqa: PLC0415

    record = log.map or {}
    if any(float(v) for v in (record.get("mgrs_offset") or ())) or float(
        record.get("z_offset") or 0.0
    ):
        logger.warning(
            "%s is in the run's local frame, which its map frame is offset from; "
            "the scenes keep the run's own map",
            lanelet2_path,
        )
        return None
    path = lanelet2_path.resolve()
    if not path.is_file():
        logger.warning(
            "The driver's local map %s is not here; writing without a map "
            "(pass --lanelet2 to relocate it)",
            path,
        )
        return None
    # Every point at its local tags as it is read, so the resource, the lanes
    # and the route graph (which places the points there again, a no-op) are
    # all in that frame: not a projection of the auxiliary lat/lon.
    return _read_map(path, None, LOCAL_XY, (path.stat().st_mtime_ns, None))


def _load_map(
    log: _Log,
    lanelet2_path: Optional[Path],
    xodr_path: Optional[Path],
    projector_type: Optional[str],
) -> Optional[_Map]:
    """The run's Lanelet2 map, read as the run read it (so it lands in the frame
    the log's ``mgrs_offset`` and ``z_offset`` convert the poses into);
    ``None`` when there is none to read."""
    first = next(iter(log.decisions.observations.values()), {})
    if first.get("local_map"):
        # A policy's map set uses local tags, even when the run map uses
        # another projection. --lanelet2 can relocate that same file.
        return _local_map(log, lanelet2_path or Path(first["local_map"]))
    record = log.map or {}
    lanelet2_record = record.get("lanelet2") or {}
    if lanelet2_path is None:
        if not lanelet2_record.get("path"):
            if xodr_path is not None:
                # It anchors a Lanelet2 map, and there is none to anchor.
                logger.warning(
                    "The log names no Lanelet2 map: the OpenDRIVE file %s is not "
                    "used, and the scene is written without a map (pass "
                    "lanelet2_path to give it one)",
                    xodr_path,
                )
            return None
        lanelet2_path = Path(lanelet2_record["path"])
        if not lanelet2_path.is_file():
            logger.warning(
                "The run's Lanelet2 map %s is not here; the scene is written without a "
                "map (pass lanelet2_path to give it one)",
                lanelet2_path,
            )
            return None
        # The run's OpenDRIVE goes with the run's map only: a map given in its
        # place is anchored by its own descriptor, or by xodr_path.
        if xodr_path is None and (record.get("opendrive") or {}).get("path"):
            candidate = Path(record["opendrive"]["path"])
            xodr_path = candidate if candidate.is_file() else None
    loaded = _read_map(
        lanelet2_path.resolve(),
        None if xodr_path is None else xodr_path.resolve(),
        projector_type if projector_type is not None else record.get("projector_type"),
        (
            lanelet2_path.stat().st_mtime_ns,
            None if xodr_path is None else xodr_path.stat().st_mtime_ns,
        ),
    )
    if lanelet2_record.get("sha256") and lanelet2_record["sha256"] != loaded.digest:
        logger.warning(
            "%s is not the Lanelet2 map the run read (SHA-256 %s, the log says %s)",
            lanelet2_path,
            loaded.digest,
            lanelet2_record["sha256"],
        )
    return loaded


def _element_lights(log: _Log, loaded: _Map, frame: _MapFrame) -> dict[int, int]:
    """The CARLA light (its id) each traffic light regulatory element shows.

    One switching an OpenDRIVE signal the element's controller names, as
    ``TrafficSignalAction`` maps them; else the first light, in the log's
    order, that stops a lanelet the element governs or one before it
    (:func:`~..utils.light_lanes.elements_ahead`): on the lanes its OpenDRIVE
    signal names (:func:`~..utils.light_lanes.signal_stops`), else at its stop
    waypoints -- where CARLA puts those, at its own junction's start, is not
    where a Lanelet2 map draws the stop line.  The lanes never give an element
    a light whose signal another element's controller controls
    (:func:`~..utils.traffic_light.owned_by_another_element`, #4346).
    """
    by_signal: dict[str, int] = {}
    for light in log.lights:
        if light.get("opendrive_id") is not None:
            by_signal.setdefault(str(light["opendrive_id"]), int(light["id"]))
    lights: dict[int, int] = {}
    for element, signals in loaded.signals.items():
        switched = [by_signal[signal] for signal in signals if signal in by_signal]
        if switched:
            lights[element] = switched[0]
    for light in log.lights:
        signal_id = light.get("opendrive_id")
        stops = loaded.stops.get(str(signal_id))
        for stop in stops if stops is not None else light.get("stops") or ():
            point = frame.positions(np.array(stop[:3], dtype=np.float64))[:2]
            for element in elements_ahead(loaded.lanes, point):
                if signal_id is not None and owned_by_another_element(
                    loaded.owners, signal_id, element
                ):
                    continue
                lights.setdefault(element, int(light["id"]))
    return lights


def _fill_metadata(scene: pb.T4Scene, log: _Log, stem: str) -> None:
    metadata = scene.scene_metadata
    metadata.scene_id = stem
    # Every object row is the simulator's world state, not a perception output.
    metadata.object_annotation_source = pb.SceneMetadata.SIMULATOR
    if log.world.get("episode") is not None:
        metadata.recording_id = str(log.world["episode"])
    # Every tag is key:value: T4Scene refuses a bare one (data/tags.py).
    metadata.tags.append("source:autoware_carla_scenario")
    if log.map is not None and log.map.get("name"):
        metadata.tags.append(f"map:{log.map['name']}")
    if log.result is not None:
        # An invalid run did not test its scenario: neither a pass nor a
        # failure (#4391).  Only a JSON true is a pass: bool("false") would
        # tag a failed run as passed.
        metadata.tags.append(f"result:{record_verdict(log.result)}")


def _fill_ego(
    scene: pb.T4Scene,
    log: _Log,
    frames: Sequence[int],
    ego_id: int,
    ego: _Actor,
    frame: _MapFrame,
    rear_axle: float,
) -> list[Optional[npt.NDArray[np.float64]]]:
    """Write the ego's rows; return its origin (map-frame x, y) on each row,
    ``None`` on a row it is not on.

    The pose and the velocity are both ``base_link``'s, *rear_axle* along the
    ego's x axis from its origin.  The log has the origin's velocity, so the
    rigid-body lever arm is added where the tick has the ego's angular
    velocity: ``v_base_link = v_origin + w x r``, ``r`` the rotated
    ``(rear_axle, 0, 0)``, all in the map frame (``driver.observation``'s
    ``ego_observation`` does the same in the rig frame).  Without it a turning
    ego's ``base_link`` would slide sideways at ``yaw_rate * rear_axle``.

    The motion goes in the contract's 3D fields, all in the scene's axes:
    ``poses_3d``, ``velocities_3d`` and ``angular_velocities_3d``.  A reader
    derives the planar pose, velocity and longitudinal speed from them; the
    contract has no planar fields of its own.

    An unknown value (null in the log, NaN here) is never written as
    available: a row whose pose is not finite is a row the ego is not on; a
    velocity component that is not finite is masked; an angular velocity that
    is not finite adds no lever arm (the row keeps the origin's velocity, as
    a log without angular velocities does) and has its unknown components
    masked.  A box whose size is unknown leaves the shape's lengths out.
    """
    count = len(frames)
    poses_3d = np.tile(np.eye(4), (count, 1, 1))
    velocities = np.zeros((count, 3))
    angular = np.zeros((count, 3))
    spun = np.zeros(count, dtype=bool)
    origins: list[Optional[npt.NDArray[np.float64]]] = [None] * count
    for row, carla_frame in enumerate(frames):
        states = log.states(carla_frame)
        mine = states[states[:, 0] == ego_id]
        if not len(mine):
            continue
        state = mine[0]
        if not np.isfinite(state[1:7]).all():
            continue
        rotation = _rotations(_MapFrame.angles(state[None, 4:7]))[0]
        origin = frame.positions(state[1:4])
        base_link = origin + rotation[:, 0] * rear_axle
        velocity = state[7:10] * _FLIP_Y
        carla_angular = log.angular_velocities.get(carla_frame, {}).get(ego_id)
        if carla_angular is not None:
            omega = np.radians(np.array(carla_angular) * _FLIP_AXIAL)
            if np.isfinite(omega).all():
                velocity = velocity + np.cross(omega, rotation[:, 0] * rear_axle)
            angular[row] = omega
            spun[row] = True
        poses_3d[row, :3, :3] = rotation
        poses_3d[row, :3, 3] = base_link
        velocities[row] = velocity
        origins[row] = origin[:2]
    available = np.array([origin is not None for origin in origins])
    missing = ~available
    message = scene.ego
    message.poses_3d.CopyFrom(_array(poses_3d, "f8", missing[:, None, None]))
    message.velocities_3d.CopyFrom(
        _array(velocities, "f8", missing[:, None] | ~np.isfinite(velocities))
    )
    if spun.any():
        message.angular_velocities_3d.CopyFrom(
            _array(angular, "f8", ~spun[:, None] | ~np.isfinite(angular))
        )
    message.available.CopyFrom(_array(available, "?"))
    changes = log.turn_indicators.get(ego_id)
    if changes is not None:
        # Each row shows the state from the last change at or before it;
        # unknown before the first, and on a row the ego is not on.
        indicators = np.zeros(count, dtype=np.int64)
        unknown = missing.copy()
        for row, carla_frame in enumerate(frames):
            state = indicator_at(changes[0], changes[1], carla_frame)
            if state is None:
                unknown[row] = True
            else:
                indicators[row] = _TURN_INDICATORS.get(state, 0)
        message.turn_indicators.CopyFrom(_array(indicators, "i8", unknown))
    ex, ey, _ = ego.extent
    # An unknown size leaves its field out (each has presence).
    if math.isfinite(ex):
        message.shape.length = 2.0 * ex
    if math.isfinite(ey):
        message.shape.width = 2.0 * ey
    if math.isfinite(ego.center[0] + ex):
        message.shape.base_link_to_front = ego.center[0] + ex - rear_axle
    message.shape.base_link_to_rear_axle = 0.0
    return origins


def _fill_annotations(
    scene: pb.T4Scene,
    log: _Log,
    frames: Sequence[int],
    ego_id: int,
    ego_origins: Sequence[Optional[npt.NDArray[np.float64]]],
    frame: _MapFrame,
    max_distance_m: Optional[float],
) -> None:
    """Write every other road user's box on each row, a tick at a time.

    With *max_distance_m*, a row the ego is not on has its objects
    unavailable: there is nothing for them to be near.

    An unknown value (null in the log, NaN here) is never written: a road
    user whose position or rotation on a tick is not finite is left out of
    that row (as one whose height is unknown is off the scene,
    :meth:`_Log.present`), one whose box's size or centre is not finite out
    of every row, and a velocity component that is not finite is masked.
    """
    others = {i: actor for i, actor in log.actors.items() if i != ego_id}
    # The road users whose box is known: the others have no box to write.
    boxed = {
        i
        for i, actor in others.items()
        if np.isfinite(actor.extent + actor.center).all()
    }
    available = np.array([f in log.rows for f in frames])
    if max_distance_m is not None:
        available &= np.array([origin is not None for origin in ego_origins])
    rows: list[tuple[npt.NDArray[Any], ...]] = []
    for row, carla_frame in enumerate(frames):
        states = log.states(carla_frame) if available[row] else _NO_STATES
        ids = states[:, 0].astype(np.int64)
        keep = (
            log.present(states, carla_frame)
            & (ids != ego_id)
            & _finite_rows(states[:, 1:7])
            & np.array([int(i) in boxed for i in ids], dtype=bool)
        )
        origins = frame.positions(states[:, 1:4])
        centre = ego_origins[row]
        if max_distance_m is not None and centre is not None:
            keep &= np.hypot(*(origins[:, :2] - centre).T) <= max_distance_m
        # One a fault had the policy not see is out of its scene.
        faults = log.faults.get(carla_frame, {})
        if faults:
            keep &= np.array(
                [faults.get(int(i), _SEEN).visible for i in ids], dtype=bool
            )
        # One the sensors had the policy not see is out of it too.
        unseen = log.unseen.get(carla_frame)
        if unseen:
            keep &= np.array([int(i) not in unseen for i in ids], dtype=bool)
        states, ids, origins = states[keep], ids[keep], origins[keep]
        actors = [others[int(i)] for i in ids]
        centres, headings, angles = box_poses(frame, states, actors)
        extents = np.array([a.extent for a in actors]).reshape(-1, 3)
        dimensions = 2.0 * extents[:, [1, 0, 2]]  # (width, length, height)
        labels = np.array([_label(a.type_id) for a in actors], dtype=np.int64)
        for n, actor_id in enumerate(ids):
            fault = faults.get(int(actor_id))
            if fault is None:
                continue
            width, length, height = dimensions[n]
            length, width, height = fault.size(length, width, height)
            dimensions[n] = (width, length, height)
            if fault.category is not PerceivedCategory.ACTUAL:
                labels[n] = t4_label(fault.category)
        rows.append(
            (
                centres,
                dimensions,
                headings,
                states[:, 7:9] * _FLIP_Y[:2],
                labels,
                ids,
                _quaternions(angles),
            )
        )
    positions, dimensions, headings, velocities, labels, track_ids, orientations = (
        np.concatenate(column) for column in zip(*rows)
    )
    # Every road user is a box (the contract's other groups, cylinders and
    # polygons, are left absent).
    boxes = scene.annotations.values.boxes
    boxes.positions.CopyFrom(_array(positions, "f8"))
    boxes.dimensions.CopyFrom(_array(dimensions, "f8"))
    boxes.headings.CopyFrom(_array(headings, "f8"))
    boxes.velocities.CopyFrom(_array(velocities, "f8", ~np.isfinite(velocities)))
    boxes.labels.CopyFrom(_array(labels, "i8"))
    boxes.orientations.CopyFrom(_array(orientations, "f8"))
    boxes.track_ids.values.extend(
        common.OptionalString(value=str(i)) for i in track_ids
    )
    counts = [len(row[0]) for row in rows]
    scene.annotations.box_offsets.CopyFrom(
        _array(np.concatenate([[0], np.cumsum(counts)]), "i8")
    )
    scene.annotations.available.CopyFrom(_array(available, "?"))


def _fill_lights(
    scene: pb.T4Scene, log: _Log, frames: Sequence[int], group_lights: Mapping[int, int]
) -> None:
    """Write each traffic light regulatory element's lamps on every row.

    A group is a regulatory element of the map, its first element the round
    lamp of the CARLA light it shows (:func:`_element_lights`): its colour, on
    -- off for CARLA's ``Off`` -- and unknown otherwise. An arrow lamp the
    runtime lit green beside it (``light_arrows``) follows as another element,
    green and on. A consumer derives the lanelets' states from the map's
    regulatory elements, as for any source.
    """
    groups = sorted(group_lights)
    available = np.array([f in log.rows for f in frames])
    colors: list[int] = []
    shapes: list[int] = []
    statuses: list[int] = []
    offsets = [0]
    for carla_frame in frames:
        if carla_frame not in log.rows:
            continue
        lights = log.rows[carla_frame][1]
        arrows = log.arrows.get(carla_frame, {})
        for group in groups:
            light = group_lights[group]
            state = lights.get(light, "").lower()
            colors.append(_COLORS.get(state, 0))
            shapes.append(_CIRCLE)
            statuses.append(_STATUSES.get(state, _STATUS_UNKNOWN))
            for arrow in arrows.get(light, ()):
                colors.append(_ARROW_COLOR)
                shapes.append(_ARROW_SHAPES[arrow])
                statuses.append(_STATUS_ON)
            offsets.append(len(colors))
    rows = int(available.sum())
    values = scene.traffic_lights.values
    values.group_ids.CopyFrom(_array(np.tile(groups, rows), "i8"))
    values.element_offsets.CopyFrom(_array(offsets, "i8"))
    values.element_colors.CopyFrom(_array(colors, "i8"))
    values.element_shapes.CopyFrom(_array(shapes, "i8"))
    values.element_statuses.CopyFrom(_array(statuses, "i8"))
    values.element_confidences.CopyFrom(_array(np.ones(len(colors)), "f8"))
    scene.traffic_lights.group_offsets.CopyFrom(
        _array(np.concatenate([[0], np.cumsum(available * len(groups))]), "i8")
    )
    scene.traffic_lights.available.CopyFrom(_array(available, "?"))


def trajectory_log_to_t4_scene(
    log_path: Path | str,
    *,
    step_s: float = 0.1,
    current_index: int = 0,
    max_distance_m: Optional[float] = 100.0,
    rear_axle_offset_m: Optional[float] = None,
    with_map: bool = True,
    lanelet2_path: Optional[Path | str] = None,
    xodr_path: Optional[Path | str] = None,
    projector_type: Optional[str] = None,
    with_route: bool = True,
    lidar: bool = False,
    cameras: bool = False,
    sensor_step_s: Optional[float] = None,
) -> T4SceneExport:
    """Convert a trajectory log into a T4Scene and the map resource it names.

    Args:
        log_path: The run's ``{stem}.trajectory.jsonl``.
        step_s: The scene's time step: a multiple of the log's tick
            (``FIXED_DELTA_SECONDS``).  The default, 0.1 s, is the T4 datasets'.
        current_index: The scene's decision anchor, the row its history ends
            at; 0 makes the whole run its recorded future.  Negative counts
            from the end.
        max_distance_m: The road users within this distance of the ego are
            the scene's objects; ``None`` takes all of them.
        rear_axle_offset_m: Where the ego's ``base_link``, the rear axle, is
            from its actor origin along its x axis (negative: behind).  By
            default as the run took it (the log's ``rear_axle`` record), else
            half its box's half-length behind (``-0.5 * extent.x``, a quarter
            of its length), as the run itself takes it on CARLA UE5
            (``driver.rear_axle_offset_m``).  Any finite value; NaN and
            infinity are refused, as is a ``rear_axle`` record the log holds
            with one.
        with_map: Write the run's Lanelet2 map as the scene's map.
        lanelet2_path: The Lanelet2 map to use instead of the one the log
            names (a map moved since the run).
        xodr_path: The OpenDRIVE file read for the map's origin, likewise.
        projector_type: The projection to read the map with, instead of the
            run's.
        with_route: Store the route available at each row, including reroutes
            and withdrawals. Only logs without route observations use the driven path.
        lidar: Write the LiDARs' sweeps, from the run's T4 dataset
            (``{stem}.t4`` beside the log, ``t4.enabled``).
        cameras: Write the cameras' images, uncompressed, from there too.
        sensor_step_s: The time between two rows with sensor data, a multiple
            of *step_s* counted from the current row; every row by default.

    Raises:
        SensorDataTooLargeError: If the sensor data does not fit in a scene.
        ValueError: If the log has no tick or no ego, *step_s* or
            *current_index* does not fit it, *max_distance_m* is not
            positive and finite, *rear_axle_offset_m* is not finite, or the
            log's ``rear_axle`` record's offset is not; or, with *lidar* or
            *cameras*, if the run's T4 dataset is not there or is relative to
            another ``base_link`` than the scene, or *sensor_step_s* is not a
            multiple of *step_s*.
    """
    max_distance_m = checked_max_distance(max_distance_m)
    if rear_axle_offset_m is not None:
        rear_axle_offset_m = checked_rear_axle_offset(rear_axle_offset_m)
    path = Path(log_path)
    log = _read_log(path, step_s=step_s)
    step = log.step_frames
    every_rows = sensor_rows(sensor_step_s, step_s)
    frames = list(range(log.first_frame, log.last_frame + 1, step))
    if not -len(frames) <= current_index < len(frames):
        raise ValueError(
            f"current_index={current_index} is outside the scene's {len(frames)} rows"
        )
    stem = scene_stem(path.name)
    loaded = None
    if with_map:
        loaded = _load_map(
            log,
            None if lanelet2_path is None else Path(lanelet2_path),
            None if xodr_path is None else Path(xodr_path),
            projector_type,
        )
    scene = log_to_scene(
        log,
        frames,
        current_index % len(frames),
        stem,
        loaded,
        max_distance_m=max_distance_m,
        rear_axle_offset_m=rear_axle_offset_m,
        source=str(path),
    )
    decisions = log.decisions if log.decisions.observations else None
    if decisions is not None:
        log.routes = decisions.apply(scene, frames, log.tick_ns)
    if with_route and loaded is not None and loaded.route is not None:
        if log.routes:
            _recorded_routes(scene, frames, log)
        else:
            _fill_route(scene, driven_route(scene, loaded.route))
    if lidar or cameras:
        # Inside: it reads the dataset with the replay package, which reads
        # scenes with this one.
        from .sensors import fill_sensors, read_run_sensors  # noqa: PLC0415

        sensors = read_run_sensors(
            path.with_name(f"{stem}.t4"), lidar=lidar, cameras=cameras
        )
        ego_id = ego_of(log, str(path))
        rear_axle = _rear_axle(log, ego_id, rear_axle_offset_m)
        # The log rounds the offset to a millimetre, the dataset does not.
        if not math.isclose(rear_axle, sensors.rear_axle_offset_m, abs_tol=1e-3):
            raise ValueError(
                f"{path}: the run's sensor data is relative to a base_link "
                f"{sensors.rear_axle_offset_m} m from the ego's origin, and the "
                f"scene's is {rear_axle} m from it (rear_axle_offset_m)"
            )
        fill_sensors(
            scene, sensors, frames, step, tick_ns=log.tick_ns, every_rows=every_rows
        )
    return T4SceneExport(
        scene=scene,
        map_resource=None if loaded is None else loaded.resource,
        planning_outputs=decisions.plans
        if decisions and decisions.plans.outputs
        else None,
        control_outputs=decisions.controls
        if decisions and decisions.controls.outputs
        else None,
    )


def ego_poses(ego: pb.EgoSequence) -> npt.NDArray[np.float64]:
    """The ego's planar ``base_link`` poses, ``[T, 3]`` x/y/yaw, from its
    ``poses_3d``: the translation's x and y and the rotation's heading, as the
    T4Scene derives them."""
    transforms = np.asarray(array_from_proto(ego.poses_3d))
    yaw = np.arctan2(transforms[:, 1, 0], transforms[:, 0, 0])
    return np.column_stack([transforms[:, 0, 3], transforms[:, 1, 3], yaw])


def driven_route(scene: pb.T4Scene, graph: RouteGraph) -> list[int]:
    """The lanelets the ego of *scene* drove along, in order: its ``base_link``
    on the rows it is on, a point every :data:`_ROUTE_SPACING_M` metres, walked
    along *graph* (:meth:`RouteGraph.match`) -- straight on, through a
    junction's branch and across a lane change, as a live scene's road ahead
    is.  Empty when the ego hardly moved or drove on no lanelet.

    The log does not say what route the ego was given -- the scenario's
    waypoints, or the one Autoware planned -- so this is the route as driven:
    Autoware's route would also hold the lanelets beside it that it could
    have changed to.
    """
    ego = scene.ego
    poses = ego_poses(ego)
    available = array_from_proto(ego.available)
    kept: list[npt.NDArray[np.float64]] = []
    for xy in poses[available, :2]:
        if not kept or float(np.linalg.norm(xy - kept[-1])) >= _ROUTE_SPACING_M:
            kept.append(xy)
    if len(kept) < 2:
        return []
    return graph.match(np.array(kept))


def _route_data(lanelet_ids: Sequence[int]) -> pb.RouteData:
    """A route as the contract writes one: each lanelet a segment of its own,
    the way the route runs (``RouteSegment``, one lane and no alternative).
    The route walks one lane per lanelet, so a segment has nothing else to
    choose between."""
    return pb.RouteData(
        segments=[
            pb.RouteSegment(lane_ids=[int(i)], preferred_lane_id=int(i))
            for i in lanelet_ids
        ]
    )


def _recorded_routes(scene: pb.T4Scene, frames: Sequence[int], log: _Log) -> None:
    """Hold the most recent route, never a future route or an inferred replacement."""
    start_ns = int(array_from_proto(scene.timestamps_ns)[0])
    changes = iter(log.routes)
    change = next(changes, None)
    held = -1
    indices = []
    for frame in frames:
        while change is not None and change[0] <= frame:
            at, ids = change
            held = -1
            if ids:
                held = len(scene.routes.rows)
                route = _route_data(ids)
                route.timestamp_ns = start_ns + (at - log.first_frame) * log.tick_ns
                scene.routes.rows.append(route)
            change = next(changes, None)
        indices.append(held)
    if scene.routes.rows:
        scene.routes.indices.CopyFrom(_array(indices, "i8"))


def _fill_route(scene: pb.T4Scene, lanelet_ids: Sequence[int]) -> None:
    """Write *lanelet_ids* as the route of every row, as a live scene writes
    its route; nothing when there are none."""
    if not lanelet_ids:
        return
    rows = int(scene.timestamps_ns.shape[0])
    _route_on_every_row(scene, _route_data(lanelet_ids), rows)


def _route_on_every_row(scene: pb.T4Scene, route: pb.RouteData, rows: int) -> None:
    """*route* as the route of each of *rows* rows: one shared observation that
    every row indexes (``RouteSequence``, tier4/e2e-devkit#171)."""
    scene.routes.rows.append(route)
    scene.routes.indices.CopyFrom(_array(np.zeros(rows, dtype=np.int64), "i8"))


def ego_of(log: _Log, source: str = "the log") -> int:
    """The id of *log*'s ego.

    Raises:
        ValueError: If it has none, or more than one (#3798): which one the
            scene is of would otherwise be down to the log's order.
    """
    egos = [i for i, actor in log.actors.items() if is_ego(actor.role)]
    if not egos:
        raise ValueError(
            f"{source} has no ego (an actor whose role is 'ego' or 'hero')"
        )
    if len(egos) > 1:
        raise ValueError(
            f"{source} has more than one ego (actors whose role is 'ego' or "
            f"'hero'): {', '.join(str(i) for i in egos)}"
        )
    return egos[0]


def _rear_axle(log: _Log, ego_id: int, given: Optional[float]) -> float:
    """Where the ego's ``base_link`` is from its origin: *given*, else as the
    run took it, else half the box's half-length (a quarter of its length)
    behind the origin, where the run takes it on CARLA UE5 without wheel
    positions.  NaN when only the box could say and its length is unknown."""
    if given is not None:
        return given
    return log.rear_axles.get(ego_id, -0.5 * log.actors[ego_id].extent[0])


def log_to_scene(
    log: _Log,
    frames: Sequence[int],
    current_index: int,
    stem: str,
    loaded: Optional[_Map],
    *,
    max_distance_m: Optional[float] = 100.0,
    rear_axle_offset_m: Optional[float] = None,
    source: str = "the log",
    element_lights: Optional[Mapping[int, int]] = None,
) -> pb.T4Scene:
    """The scene of *log*'s rows on *frames* (CARLA frames on its grid), its
    decision anchor at *current_index*: what :func:`trajectory_log_to_t4_scene`
    writes, from a log read whole or fed live; *loaded* is its map, if any.
    *element_lights* is :func:`_element_lights` of the log and map, when the
    caller keeps it; worked out here otherwise.

    Raises:
        ValueError: If the log has no ego, or more than one.
    """
    ego_id = ego_of(log, source)
    ego = log.actors[ego_id]
    scene = pb.T4Scene(current_index=current_index)
    _fill_metadata(scene, log, stem)
    # Nanoseconds since the log's first frame: one clock for every scene of a
    # run, however late its rows start.  A live log's scenes count from the
    # run's clock's first frame too, once it has started; a run-up's scenes,
    # before it, from their first tick (t4_scene.live).
    scene.timestamps_ns.CopyFrom(
        _array([(f - log.first_frame) * log.tick_ns for f in frames], "i8")
    )
    scene.frame_indices.CopyFrom(_array(frames, "i8"))
    _register_in_map_frame(scene)

    frame = _MapFrame.of(log.map)
    rear_axle = _rear_axle(log, ego_id, rear_axle_offset_m)
    if not math.isfinite(rear_axle):
        # Only the box's half-length can be unknown (null in the log): an
        # offset given or recorded is checked finite.
        logger.warning(
            "%s: the ego's box length is unknown, and no rear_axle record gives "
            "its base_link: taking its origin as its base_link (pass "
            "rear_axle_offset_m to give one)",
            source,
        )
        rear_axle = 0.0
    ego_origins = _fill_ego(scene, log, frames, ego_id, ego, frame, rear_axle)
    _fill_annotations(scene, log, frames, ego_id, ego_origins, frame, max_distance_m)
    if loaded is None:
        return scene
    reference = scene.map
    reference.sha256 = loaded.resource.sha256
    reference.scope = pb.MapReference.FULL
    reference.has_elevation = True
    reference.map_id = f"lanelet2-sha256:{loaded.digest}"
    _register_in_map_frame(reference)
    if element_lights is None:
        element_lights = _element_lights(log, loaded, frame)
    _fill_lights(scene, log, frames, element_lights)
    return scene


def write_t4_scene(
    log_path: Path | str,
    output_dir: Optional[Path | str] = None,
    **options: Any,
) -> tuple[Path, Optional[Path]]:
    """Convert *log_path* and write ``{stem}.t4scene.pb`` and, with a map,
    ``{stem}.t4scene.map.pb`` beside it (or in *output_dir*).

    Nonempty decision streams are saved as ``{stem}.t4scene.planning.pb``
    and ``{stem}.t4scene.control.pb`` with the exported Scene ID.

    Each file is written in one rename (:func:`write_bytes_atomically`): a
    run killed while it writes leaves no truncated message, which would
    often still parse.  The scene goes last, and a scene of an earlier export
    is removed first, so a scene on disk always has the map it names beside
    it; an export without a map removes the map an earlier one wrote, which
    the new scene does not name.

    *options* are :func:`trajectory_log_to_t4_scene`'s.

    Returns:
        The scene's path and the map resource's (``None`` without a map).
    """
    path = Path(log_path)
    export = trajectory_log_to_t4_scene(path, **options)
    directory = path.parent if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = scene_stem(path.name)
    scene_path = directory / f"{stem}{SCENE_SUFFIX}"
    scene_path.unlink(missing_ok=True)
    for suffix, batch in (
        (T4SCENE_PLANNING_SUFFIX, export.planning_outputs),
        (T4SCENE_CONTROL_SUFFIX, export.control_outputs),
    ):
        target = directory / f"{stem}{suffix}"
        if batch is not None:
            write_bytes_atomically(target, batch.SerializeToString(deterministic=True))
        else:
            target.unlink(missing_ok=True)
    map_path = directory / f"{stem}{MAP_SUFFIX}"
    if export.map_resource is None:
        map_path.unlink(missing_ok=True)
    else:
        write_bytes_atomically(
            map_path, export.map_resource.SerializeToString(deterministic=True)
        )
    write_bytes_atomically(
        scene_path, export.scene.SerializeToString(deterministic=True)
    )
    return scene_path, None if export.map_resource is None else map_path
