"""The rollout so far as a T4Scene, built while it runs, for a T4Scene driver.

A driver policy that plans from T4Scenes (``carla_driver_interface``'s
``T4SceneDriver``, ``driver.t4_scene``) is sent the run's history with every
drive.  :class:`LiveT4Scene` builds it the way a finished run's trajectory log
is converted (:func:`~autoware_carla_scenario.t4_scene.convert.log_to_scene`):
a trajectory recorder writes the same records, here into an in-memory log
instead of a file, and each scene is that log's last rows.  The run's scene and
its file export cannot drift apart.

On top of the log, each scene carries what a live policy is given and a log
does not hold, on the rows it has them:

* the ego's velocity and acceleration as the policy is told them (with the
  egodriver's observations: of ``base_link``, the acceleration an estimate),
  its angular velocity and front tyres' angle, and the odometry times -- the
  vectors in the policy's level rig frame, turned into the scene's axes by the
  row's yaw alone (#2864);
* the current LiDAR sweep, ``[N, 5]`` in the ego's ``base_link`` frame --
  the sensor is fixed to the vehicle, so pitched and rolled with it, the
  frame of the row's ``poses_3d`` -- T4's layout: intensity on the 0-255 scale, the fifth column zero;
* the cameras' images the policy is sent, new on the current row, as rendered
  (RGB, before the JPEG the egodriver observations carry), when the driver
  entity gives them (``driver.t4_scene_cameras``);
* the route's lanelets -- the road ahead the policy is sent
  (``route_waypoints_in_rig``) walked along the map's lanelets, with the few
  just passed -- and the goal.

History only: the current row is the last, and it is the tick the scene is
asked for on -- a drive's -- whichever it is: the rows are ``step_s`` apart
counted back from it, so a policy stepping at any multiple of the tick (0.05,
0.15 s, ...) is shown its own tick, and the current sweep is placed on it at
its true time.  Before the run has ``history_rows`` rows, the scene has fewer
-- the driver decides what a short history means, nothing is made up here.

Once the run's clock has started, every row's time is that clock's on its
frame -- the ``t`` of the run's trajectory log, and the time the exported
scene gives it -- not the time since this log's first row: the runner records
the clock's first frame before it ticks, and the ego is first told of a tick
one after it (and, with a run-up, of ticks before it).  The first tick told
an ``elapsed`` of at least half a tick -- the clock has started -- says on
which frame the clock read 0 (#3537).  Before that -- a run-up's ticks, all
told 0 -- the times count from the first tick
taken, so the scenes' clock moves once, when the run's starts, and the
run-up's rows are before 0 from then on.  On a tick on the offline
converter's grid (a whole ``step_s`` since the clock's first frame) the rows
are the converter's.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Collection, Optional, Sequence, cast

import numpy as np
import numpy.typing as npt

from ..coordinate.projection import LOCAL_XY
from ..perception_fault import perception_faults
from ..trajectory_recorder import TrajectoryRecorder
from ._proto import t4_scene_pb2 as pb
from .convert import (
    _TICK_NS,
    _array,
    _route_data,
    _route_on_every_row,
    _element_lights,
    _Log,
    _load_map,
    _Map,
    _MapFrame,
    _read_map,
    checked_rear_axle_offset,
    ego_poses,
    log_to_scene,
    map_of,
)

# The level rig's rotations and the LiDAR sweep in T4's layout are
# t4_scene._live_geometry's, re-exported here under their old names.
from ._live_geometry import _t4_points as _t4_points
from ._live_geometry import _yaw_rotations as _yaw_rotations
from .grid import checked_max_distance, step_frames
from .route import RouteGraph
from .sensors import CameraModel, camera_message

__all__ = ["CameraImage", "EgoExtras", "LiveT4Scene"]

logger = logging.getLogger(__name__)

#: Route lanelets the ego has passed that a scene's route keeps, as the closed
#: loop's policies did (the route Autoware's planner is given starts behind
#: the ego).
_ROUTE_KEPT_BEHIND = 4
#: How far the ego may be from a route lanelet's centreline and be on it.
_ON_ROUTE_M = 3.0


@dataclass(frozen=True)
class EgoExtras:
    """What the policy is told of the ego on one tick beyond its pose and velocity.

    The vectors are in the policy's rig frame (``driver.observation``'s
    ``ego_observation``): ``base_link`` turned by the ego's yaw alone, level
    on the ground however the road tilts it -- not the pitched and rolled
    ``poses_3d`` frame.

    Attributes:
        acceleration_rig: ``(2,)`` acceleration in the rig frame, m/s^2.
        velocity_rig: ``(2,)`` velocity in the rig frame (of ``base_link``,
            not the actor's origin the log records), m/s; ``None`` keeps the
            log's.
        angular_velocity: ``(3,)`` body angular velocity, rad/s.
        tire_steering_angle: The front tyres' angle, rad, positive to the left;
            ``None`` when the vehicle cannot say.
    """

    acceleration_rig: npt.NDArray[np.float64]
    angular_velocity: npt.NDArray[np.float64]
    tire_steering_angle: Optional[float] = None
    velocity_rig: Optional[npt.NDArray[np.float64]] = None


@dataclass(frozen=True)
class CameraImage:
    """A camera's image on the current row.

    Attributes:
        name: The camera's :attr:`~.sensors.CameraModel.name`.
        image_bgr: ``(H, W, 3)`` BGR pixels, as the camera sensor gives them.
        age_ns: How long before the current row it was rendered.
    """

    name: str
    image_bgr: npt.NDArray[np.uint8]
    age_ns: int = 0


class _Discard:
    """A stream that keeps nothing: the live recorder's records go to its log."""

    def write(self, data: bytes) -> int:
        return len(data)

    def close(self) -> None:
        pass


class _LiveRecorder(TrajectoryRecorder):
    """A trajectory recorder whose records feed a log in memory, not a file."""

    def __init__(self, log: _Log, **kwargs: Any) -> None:
        super().__init__(Path(os.devnull), **kwargs)
        self._log = log

    def _open(self) -> IO[bytes]:
        # Written to only, as a file is.
        return cast(IO[bytes], _Discard())

    def _discard_unstarted(self) -> None:
        """Nothing: no file was opened, and :attr:`path` is ``os.devnull``,
        which a failing start must not remove (#2762)."""

    def _emit(self, record: dict[str, Any]) -> None:
        self._log.feed(record)

    @staticmethod
    def _state_value(value: float) -> float:
        """Unrounded: a scene's poses are the ones the policy is told, not a
        file's millimetres."""
        return float(value)


class LiveT4Scene:
    """The run's history as a T4Scene, rows ``step_s`` apart, as it runs.

    Args:
        history_rows: Rows a scene holds, the current one included.
        step_s: The rows' step, counted back from the current tick: a
            multiple of the tick.
        max_distance_m: Road users this close to the ego are its objects.
        rear_axle_offset_m: Where the ego's ``base_link`` is from its actor
            origin, as the run takes it; by default as the recorder reads it.
            Any finite value (negative: behind); NaN and infinity are refused.
        wheel_base_m: The ego's wheel base, written in its shape; ``None``
            leaves it out (CARLA 0.10 reports no wheel positions).
        cameras: The cameras whose images the scenes are given, in the order
            the scenes hold them.
        map_source, lanelet2_path, opendrive_path, projector_type: The run's
            map, as the trajectory recorder takes them.
    """

    def __init__(
        self,
        history_rows: int,
        *,
        step_s: float = 0.1,
        max_distance_m: Optional[float] = 100.0,
        rear_axle_offset_m: Optional[float] = None,
        wheel_base_m: Optional[float] = None,
        cameras: Sequence[CameraModel] = (),
        map_source: Optional[str] = None,
        lanelet2_path: Optional[Path] = None,
        opendrive_path: Optional[Path] = None,
        projector_type: Optional[str] = None,
    ) -> None:
        if history_rows < 1:
            raise ValueError(f"history_rows must be at least 1, not {history_rows}")
        self._step_frames = step_frames(step_s)
        self.history_rows = history_rows
        self.max_distance_m = checked_max_distance(max_distance_m)
        self.rear_axle_offset_m = (
            None
            if rear_axle_offset_m is None
            else checked_rear_axle_offset(rear_axle_offset_m)
        )
        self.wheel_base_m = wheel_base_m
        self.cameras = tuple(cameras)
        # Every tick is a row the log keeps: the scene's rows are counted back
        # from whichever tick it is asked for on, not from the run's first.
        self._log = _Log(step_frames=1)
        self._recorder = _LiveRecorder(
            self._log,
            map_source=map_source,
            lanelet2_path=lanelet2_path,
            opendrive_path=opendrive_path,
            projector_type=projector_type,
        )
        self._extras: dict[int, EgoExtras] = {}
        self._route: list[int] = []
        self._lights: Optional[tuple[tuple[int, int], dict[int, int]]] = None
        self._map: Optional[_Map] = None
        self._map_read = False
        self._map_path: Optional[Path] = None
        #: Whether the recorder stopped (an error closed it): the history is
        #: frozen at its last row, and no scene is made from it any more.
        self._stopped = False
        #: The first tick taken: no row is older.  The log's ``first_frame``
        #: is instead what the rows' times count from (:meth:`record`).
        self._first_tick = -1
        #: The frame the run's clock read 0 on, once a tick has said
        #: (``None`` before: a run-up's ticks are told 0).
        self._clock_start: Optional[int] = None

    # -- recording ------------------------------------------------------------

    def start(self, world: Any) -> None:
        """Begin with the world's traffic lights and map, before the first tick."""
        self._recorder.start(world)

    def record(
        self,
        world: Any,
        elapsed: float,
        extras: Optional[EgoExtras] = None,
        *,
        unseen: Collection[int] = (),
    ) -> None:
        """Take the tick the world was just stepped to, and what the policy is
        told of the ego then; keep only the rows a scene can still read.

        *elapsed* is the run's clock on the tick, as the runner tells the ego
        (``0`` before it starts): once a tick is told more, the rows' times
        count from the frame the clock read 0 on, as the run's trajectory
        log's do; until then, from the first tick taken.

        *unseen* are the ids of the road users ``driver.actor_sensors`` have
        the policy not see on this tick
        (:meth:`~autoware_carla_scenario.driver.renderer.RendererDataBuilder.unseen_actor_ids`):
        the tick's row leaves them out, as ``renderer_data.actors`` does, and
        keeps doing so in later scenes -- the row holds what was reported on
        it.  The ego is never left out: it is not among the road users.

        Once the recorder has stopped -- an error it logged closed it -- the
        tick is not taken: the log's last row is an older tick's, whose
        extras this tick's would overwrite.  :meth:`scene` is ``None`` from
        then on (:attr:`stopped`).
        """
        if self._stopped:
            return
        self._recorder.record(world, elapsed)
        if not self._recorder.active:
            self._stop()
            return
        log = self._log
        if log.last_frame < 0:
            return
        if self._first_tick < 0:
            self._first_tick = log.last_frame
        # The rows' times are the run's clock's, as in its trajectory log and
        # the scene exported from it: counted from the frame the clock read 0
        # on -- the first tick told it has started, *elapsed* earlier.  Not
        # from the first tick taken, which is one after the clock's first
        # frame, the one the runner records before it ticks (#3537).  Before
        # then (a run-up's ticks, all told 0) they count from the first tick
        # taken, so the scenes' clock moves once, not on every tick.
        # At least half a tick: a reading of float noise above 0 is still a
        # run-up's, and must not fix the clock's start a tick late.
        ticks = elapsed * 1e9 / _TICK_NS if math.isfinite(elapsed) else 0.0
        if self._clock_start is None and ticks >= 0.5:
            self._clock_start = log.last_frame - round(ticks)
        log.first_frame = (
            self._first_tick if self._clock_start is None else self._clock_start
        )
        # How the policy is told of the road users on this row, where a
        # PerceptionFaultInjectionAction has it differ: a row keeps what was
        # reported on it, as a perception stack's history would.
        faults = perception_faults()
        if faults and log.last_frame in log.rows:
            log.faults[log.last_frame] = faults
        # And the road users the sensors did not see on it.
        if unseen and log.last_frame in log.rows:
            log.unseen[log.last_frame] = frozenset(int(i) for i in unseen)
        # Any tick may be a scene's row: the rows are counted back from the
        # tick a scene is asked for on.
        if extras is not None:
            self._extras[log.last_frame] = extras
        # The oldest row a scene asked for now, or on any later tick, can
        # show: a full history back from this tick (a young run's scene on
        # this tick starts later, but the next tick's may reach further back).
        oldest = log.last_frame - (self.history_rows - 1) * self._step_frames
        log.forget_before(oldest)
        for frame in [f for f in self._extras if f < oldest]:
            del self._extras[frame]

    @property
    def stopped(self) -> bool:
        """Whether the recorder stopped, so no scene is made any more."""
        return self._stopped

    def _stop(self) -> None:
        """The recorder stopped: say so once, and make no scene from the
        history it froze."""
        self._stopped = True
        logger.warning(
            "Live T4Scenes stopped: their trajectory recorder failed (logged "
            "above); the driver policy is sent no scene for the rest of the run"
        )

    def use_map(self, lanelet2_path: Path) -> None:
        """Put the scenes on the Lanelet2 map *lanelet2_path*, in the run's
        local frame (as a map set's is), instead of the run's own map."""
        self._map_path = Path(lanelet2_path)
        self._map = None
        self._map_read = False

    @property
    def map_resource(self) -> Optional[pb.MapResource]:
        """The run's map as the scenes reference it, read once; ``None`` without one."""
        loaded = self._loaded_map()
        return None if loaded is None else loaded.resource

    def _loaded_map(self) -> Optional[_Map]:
        """The map the files the recorder names hold; else the run's own, as
        the map manager loaded it (the frame the recorder's offsets are of)."""
        if not self._map_read:
            self._map_read = True
            try:
                if self._map_path is not None:
                    self._map = _local_map(self._log, self._map_path)
                else:
                    self._map = _load_map(self._log, None, None, None)
                if self._map is None:
                    self._map = _manager_map()
            except Exception:  # noqa: BLE001 - scenes go on without a map
                logger.warning("No map for the live T4Scenes", exc_info=True)
        return self._map

    # -- the scene --------------------------------------------------------------

    def frames(self) -> list[int]:
        """The CARLA frames of the rows a scene now holds, oldest first: the
        last tick taken, and the ones a step, two, ... before it, back to the
        first tick taken."""
        log = self._log
        if log.last_frame < 0:
            return []
        current = log.last_frame
        step = self._step_frames
        back = min(self.history_rows - 1, (current - self._first_tick) // step)
        return list(range(current - back * step, current + 1, step))

    def scene(
        self,
        stem: str,
        *,
        lidar_points: Optional[npt.NDArray[np.float32]] = None,
        lidar_age_ns: int = 0,
        camera_images: Sequence[CameraImage] = (),
        route_lanelet_ids: Optional[Sequence[int]] = None,
        road_ahead: Optional[npt.NDArray[np.float64]] = None,
        road_ahead_origin: Optional[npt.NDArray[np.float64]] = None,
        goal_pose: Optional[Sequence[float]] = None,
    ) -> Optional[pb.T4Scene]:
        """The scene of the rows so far, the current one last; ``None`` before
        the first tick, and once the recorder has stopped (:attr:`stopped`):
        its history is frozen, and would be shown as now.  The driver entity
        sends the policy no scene then, as before the first tick, and the run
        goes on.

        Args:
            stem: The scene's id.
            lidar_points: The current sweep, ``[N, 4]`` x, y, z in the ego's
                ``base_link`` frame (the vehicle body's, pitched and rolled
                with it: the row's ``poses_3d``) and intensity in ``[0, 1]``.
            lidar_age_ns: How long before the current row it was taken.
            camera_images: The cameras' images new on the current row; one of
                :attr:`cameras` without any is on the row with its calibration
                alone, and a row without any image has no cameras.
            route_lanelet_ids: The route's lanelets, in order.
            road_ahead: Instead, the road ahead as ``(N, 2)`` map-frame
                points from the ego on: the route is the lanelets it runs
                along, after the few the ego has just passed.
            road_ahead_origin: Where the ego was, map frame, as the policy
                was told when the road ahead was sent; by default the
                current row's pose.
            goal_pose: ``(x, y, yaw)`` or ``(x, y, yaw, z)`` in the map
                frame, sent as every row's goal-to-scene transform
                (``goal_poses_3d``) with no roll or pitch.  Without ``z`` the
                goal is at the ego's elevation on the latest row it is on
                (``0`` when it is on none), never at ``z`` 0 below an
                elevated road.
        """
        if self._stopped:
            return None
        frames = self.frames()
        if not frames:
            return None
        loaded = self._loaded_map()
        scene = log_to_scene(
            self._log,
            frames,
            len(frames) - 1,
            stem,
            loaded,
            max_distance_m=self.max_distance_m,
            rear_axle_offset_m=self.rear_axle_offset_m,
            source="the run",
            element_lights=None if loaded is None else self._lights_on(loaded),
        )
        self._fill_ego_extras(scene, frames)
        rows = len(frames)
        now_ns = (frames[-1] - self._log.first_frame) * _TICK_NS
        if lidar_points is not None:
            scene.lidar.rows.extend(pb.LidarRow() for _ in range(rows - 1))
            sweep = pb.Lidar(
                lidar_pc=_array(_t4_points(lidar_points), "f4"),
                timestamp_ns=now_ns - int(lidar_age_ns),
            )
            scene.lidar.rows.append(pb.LidarRow(value=sweep))
        if camera_images:
            taken = {image.name: image for image in camera_images}
            scene.cameras.rows.extend(pb.CameraRow() for _ in range(rows))
            register = scene.cameras.rows[-1].value
            for model in self.cameras:
                image = taken.get(model.name)
                register.cameras.append(
                    camera_message(model)
                    if image is None
                    else camera_message(
                        model,
                        image.image_bgr[:, :, ::-1],
                        now_ns - int(image.age_ns),
                    )
                )
        if road_ahead is not None and route_lanelet_ids is None:
            loaded = self._loaded_map()
            if loaded is not None and loaded.route is not None:
                poses = ego_poses(scene.ego)
                route_lanelet_ids = self._route_along(
                    loaded.route,
                    np.asarray(road_ahead, dtype=np.float64),
                    poses[-1, :2]
                    if road_ahead_origin is None
                    else np.asarray(road_ahead_origin, dtype=np.float64),
                )
        if route_lanelet_ids is not None:
            _route_on_every_row(scene, _route_data(route_lanelet_ids), rows)
        if goal_pose is not None:
            x, y, yaw, *elevation = (float(v) for v in goal_pose)
            goal = np.eye(4)
            goal[:2, :2] = [
                [math.cos(yaw), -math.sin(yaw)],
                [math.sin(yaw), math.cos(yaw)],
            ]
            goal[:3, 3] = (x, y, elevation[0] if elevation else _ego_z(scene.ego))
            scene.goal_poses_3d.CopyFrom(_array(np.tile(goal, (rows, 1, 1)), "f8"))
        return scene

    def _lights_on(self, loaded: _Map) -> dict[int, int]:
        """:func:`_element_lights` of the run on *loaded*, worked out once: the
        lights and the map do not change while it runs."""
        key = (id(loaded), len(self._log.lights))
        if self._lights is None or self._lights[0] != key:
            frame = _MapFrame.of(self._log.map)
            self._lights = (key, _element_lights(self._log, loaded, frame))
        return self._lights[1]

    def _route_along(
        self,
        graph: RouteGraph,
        points: npt.NDArray[np.float64],
        ego: npt.NDArray[np.float64],
    ) -> list[int]:
        """The road ahead's lanelets after the few of the last route the ego
        has passed; the walk starts from the one it is on when it can."""
        here = graph.nearest(self._route, ego, _ON_ROUTE_M)
        behind = (
            []
            if here is None
            else self._route[max(0, here - _ROUTE_KEPT_BEHIND) : here]
        )
        pin = None if here is None else self._route[here]
        self._route = behind + graph.match(points, pin)
        return self._route

    def _fill_ego_extras(self, scene: pb.T4Scene, frames: Sequence[int]) -> None:
        """The ego's acceleration, angular velocity and tyre angle, on the
        rows they were told; masked on the others, but for the angular
        velocity the log has (the converter's).  The rig's vectors turn into
        the scene's axes by the row's yaw alone: the policy's rig sits level
        (``driver.observation``'s ``to_local_pose`` keeps only the yaw), so
        the row's ``poses_3d`` rotation would turn in a pitch and a roll they
        never had (#2864).  The rig's acceleration is planar: its vertical
        stays 0.  The odometry
        times are the rows' ticks, masked where the ego is unavailable: the
        contract's masks mark unknown values, and a row without the ego has
        no odometry (#2352)."""
        ego = scene.ego
        rows = len(frames)
        rotations = _yaw_rotations(
            np.frombuffer(ego.poses_3d.data, dtype="<f8").reshape(rows, 4, 4)
        )
        velocities = (
            np.frombuffer(ego.velocities_3d.data, dtype="<f8").reshape(rows, 3).copy()
        )
        velocity_mask = (
            np.frombuffer(ego.velocities_3d.mask, dtype=bool).reshape(rows, 3).copy()
            if ego.velocities_3d.HasField("mask")
            else np.zeros((rows, 3), dtype=bool)
        )
        accelerations = np.zeros((rows, 3))
        # The log's angular velocity where it has one; the policy's over it.
        if ego.HasField("angular_velocities_3d"):
            angular = (
                np.frombuffer(ego.angular_velocities_3d.data, dtype="<f8")
                .reshape(rows, 3)
                .copy()
            )
            angular_mask = (
                np.frombuffer(ego.angular_velocities_3d.mask, dtype=bool)
                .reshape(rows, 3)
                .copy()
                if ego.angular_velocities_3d.HasField("mask")
                else np.zeros((rows, 3), dtype=bool)
            )
        else:
            angular = np.zeros((rows, 3))
            angular_mask = np.ones((rows, 3), dtype=bool)
        steering = np.zeros(rows)
        told = np.zeros(rows, dtype=bool)
        steered = np.zeros(rows, dtype=bool)
        for row, frame in enumerate(frames):
            extras = self._extras.get(frame)
            if extras is None:
                continue
            told[row] = True
            rotation = rotations[row]
            ax, ay = (float(v) for v in extras.acceleration_rig[:2])
            accelerations[row] = rotation @ (ax, ay, 0.0)
            if extras.velocity_rig is not None:
                vx, vy = (float(v) for v in extras.velocity_rig[:2])
                # The rig's planar velocity; the log's vertical one stays.
                velocities[row, :2] = (rotation @ (vx, vy, 0.0))[:2]
                velocity_mask[row] = False
            angular[row] = rotation @ np.asarray(extras.angular_velocity[:3])
            angular_mask[row] = False
            if extras.tire_steering_angle is not None:
                steering[row] = extras.tire_steering_angle
                steered[row] = True
        ego.velocities_3d.CopyFrom(_array(velocities, "f8", velocity_mask))
        ego.accelerations_3d.CopyFrom(_array(accelerations, "f8", ~told[:, None]))
        ego.angular_velocities_3d.CopyFrom(_array(angular, "f8", angular_mask))
        ego.tire_steering_angles.CopyFrom(_array(steering, "f8", ~steered))
        available = (
            np.frombuffer(ego.available.data, dtype=np.bool_).reshape(rows)
            if ego.HasField("available")
            else np.ones(rows, dtype=bool)
        )
        ego.odometry_timestamps_ns.CopyFrom(
            _array(
                [(f - self._log.first_frame) * _TICK_NS for f in frames],
                "i8",
                ~available,
            )
        )
        if self.wheel_base_m is not None:
            ego.shape.wheel_base = float(self.wheel_base_m)


def _ego_z(ego: pb.EgoSequence) -> float:
    """The map-frame elevation of the ego's ``base_link`` on the latest row it
    is on, from its ``poses_3d``; ``0`` when it is on none."""
    rows = int(ego.poses_3d.shape[0]) if ego.HasField("poses_3d") else 0
    if not rows:
        return 0.0
    z = np.frombuffer(ego.poses_3d.data, dtype="<f8").reshape(rows, 4, 4)[:, 2, 3]
    on = (
        np.frombuffer(ego.available.data, dtype="?")
        if ego.HasField("available")
        else np.ones(rows, dtype=bool)
    )
    present = np.flatnonzero(on)
    return float(z[present[-1]]) if len(present) else 0.0


def _local_map(log: _Log, lanelet2_path: Path) -> Optional[_Map]:
    """A Lanelet2 map in the run's local frame (``local_x``/``local_y``), on
    the scenes' ``map`` frame; ``None`` -- the run's own map then -- when that
    frame is offset from the local one."""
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
    # Every point at its local tags as it is read, so the resource, the lanes
    # and the route graph (which places the points there again, a no-op) are
    # all in that frame: not a projection of the auxiliary lat/lon.
    return _read_map(path, None, LOCAL_XY, (path.stat().st_mtime_ns, None))


def _manager_map() -> Optional[_Map]:
    """The run's Lanelet2 map as the map manager holds it; ``None`` before one
    is loaded.  Named by its resource's digest: there is no file to name it by."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    manager = MapManager.get_instance()
    try:
        lanelet_map = manager.lanelet_map
    except RuntimeError:
        return None
    try:
        network = manager.road_network
    except RuntimeError:
        network = None
    loaded = map_of(lanelet_map, "", network)
    # Its points left where they are: the manager's map is everyone's.
    return loaded._replace(
        digest=loaded.resource.sha256, route=RouteGraph.of(lanelet_map, owned=False)
    )
