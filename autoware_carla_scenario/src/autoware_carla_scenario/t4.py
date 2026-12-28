"""T4 datasets of runs (``t4.enabled``; the ``t4`` extra).

With ``t4.enabled=true`` each run is also written as a T4 dataset, TIER IV's
nuScenes-style format that `t4-devkit <https://github.com/tier4/t4-devkit>`_
reads, in ``{stem}.t4/0/`` beside the run's other files.  Its sensors are the
driver policy's (``driver.lidars``, ``driver.cameras``), and a key frame is a
policy step (``driver.policy_timestep_s``): the ego's pose, the LiDARs' sweeps
as one ``LIDAR_CONCAT`` cloud in the ego's frame, a frame of every camera, and
the box of every vehicle and pedestrian near the ego, which CARLA knows
exactly.

Where the data comes from:

* an ego driven by a driver policy (``ego.entity=carla_driver``) feeds the
  dataset what it sends the policy (:meth:`T4Recording.feed_lidar`,
  :meth:`T4Recording.feed_camera_jpeg`) -- the sweeps already in the rig
  frame and the frames already JPEG -- so the dataset renders and encodes
  nothing of its own;
* any other ego gets the same sensors put on it by the recorder, at the same
  rate.

The dataset is written by ``autoware-carla-scenario-t4``, a Rust writer with
a PyO3 binding (``autoware_carla_scenario_t4.T4Writer``), which runs on every
key frame: it turns the CARLA states into the map frame, keeps the tables, and
hands the files to threads of its own, which write the sweeps, encode the raw
camera frames and count each box's points.  This module only reads the world
and hands it over; what the dataset holds (:class:`T4Settings`), its names
and categories, the OpenCV model of an F-theta camera and which of what a
driver entity fed is written are
:mod:`autoware_carla_scenario.t4_settings`'s, which this module re-exports
(#731).

Frames (docs/t4_dataset.md): the map frame is Autoware's (the Lanelet2 map's:
CARLA's with ``y`` flipped, plus the map's MGRS and elevation offsets); the
ego's frame (``base_link``) is at its rear axle, as the driver policy's rig.

With ``t4.mcap=true`` the finished dataset is also written as a ROS 2 bag in
MCAP, in its ``input_bag/`` (:mod:`autoware_carla_scenario.t4_bag`).

Recording is best effort, like the trajectory log: an error is logged and the
dataset stops, it never fails the scenario.
"""

from __future__ import annotations

import importlib
import logging
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import numpy.typing as npt
from carla_driver_interface.geometry import body_to_optical

from .constants import FIXED_DELTA_SECONDS
from .driver.observation import (
    lidar_points_to_rig,
    rear_axle_offset,
    sensor_pose_in_rig,
)
from .ego_base_link import ego_base_link
from .kinematics.walker_motion import WalkerVelocities, is_walker
from .sensor.base import FrameSchedule, sensor_tick_s
from .sensor.carla_camera import CarlaCameraSensorConfig, configure_camera_blueprint
from .sensor.carla_lidar import CarlaLidarSensor
from .t4_bag import INSTALL_HINT, BagUnavailableError, require_bag_writer, write_bag
from .t4_settings import (
    DATASET_SUFFIX,
    FED_KEPT,
    FED_LATER,
    FED_NO_SNAPSHOT,
    FED_NOT_NEW,
    FED_REPEATED,
    INTENSITY_SCALE,
    LIDAR_CHANNEL,
    T4Settings,
    camera_channel,
    category_of,
    dataset_path,
    fed_key_frame,
    opencv_of_ftheta,
    t4_lidar_points,
)
from .utils.clearance import HIDDEN_BELOW_M

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "DATASET_SUFFIX",
    "FED_KEPT",
    "FED_LATER",
    "FED_NOT_NEW",
    "FED_NO_SNAPSHOT",
    "FED_REPEATED",
    "INSTALL_HINT",
    "INTENSITY_SCALE",
    "LIDAR_CHANNEL",
    "T4Recorder",
    "T4Recording",
    "T4Settings",
    "T4UnavailableError",
    "active_recording",
    "camera_channel",
    "category_of",
    "dataset_path",
    "ego_rear_axle",
    "fed_key_frame",
    "opencv_of_ftheta",
    "offer_driver_sensors",
    "require_writer",
    "t4_lidar_points",
    "withdraw_driver_sensors",
]

logger = logging.getLogger(__name__)

#: The package that writes the datasets.
_WRITER_MODULE = "autoware_carla_scenario_t4"
#: The dataset version a run writes (T4's ``<dataset id>/<version>/``).
_VERSION = "0"
#: How long a key frame waits for a camera's image, in seconds: the due one
#: on a tick (as a LiDAR's sweep waits, ``_SWEEP_TIMEOUT``), or those still
#: missing when the recording closes.
_FRAME_TIMEOUT_S = 1.0
#: The most images a camera of the recorder's own keeps unwritten; the oldest
#: beyond them is dropped.  Written ones are dropped as they are written.
_FRAMES_KEPT = 8
#: The actors annotated, by blueprint prefix.
_ANNOTATED_KINDS = ("vehicle.", "walker.")
#: What every JPEG starts with (its SOI marker), which the writer checks.
_JPEG_SOI = b"\xff\xd8"

_lock = threading.Lock()
#: The recording of the run in progress, which a driver entity feeds.
_active: Optional["T4Recording"] = None
#: The rear-axle offset of a driver entity whose sensors feed the dataset, while
#: its scenario runs; None when no such entity is running.
_driver_rear_axle: Optional[float] = None


class T4UnavailableError(RuntimeError):
    """``t4.enabled`` is set, but the writer is not installed."""


def require_writer() -> ModuleType:
    """Return the writer package, or raise :class:`T4UnavailableError` saying
    how to install it.

    Called before a run starts, so a run asking for datasets it cannot write
    is refused before it spends any time on CARLA.
    """
    try:
        return importlib.import_module(_WRITER_MODULE)
    except ImportError as exc:
        raise T4UnavailableError(
            "t4.enabled is set, but autoware-carla-scenario-t4, which writes "
            f"the T4 datasets, is not installed: {INSTALL_HINT} "
            "(or set t4.enabled=false)"
        ) from exc


def active_recording() -> Optional["T4Recording"]:
    """The recording of the run in progress, if one is fed by a driver entity."""
    return _active


def offer_driver_sensors(rear_axle_offset_m: float) -> None:
    """A driver entity's scenario starts with its sensors attached and its
    rig origin *rear_axle_offset_m* from the actor: a dataset started now is
    fed by it rather than putting sensors of its own on the ego."""
    global _driver_rear_axle
    with _lock:
        _driver_rear_axle = float(rear_axle_offset_m)


def withdraw_driver_sensors() -> None:
    """The driver entity's scenario has ended: its sensors are gone."""
    global _driver_rear_axle
    with _lock:
        _driver_rear_axle = None


def ego_rear_axle(actor: Any, override: Optional[float] = None) -> float:
    """Where the run takes the ego *actor*'s rear axle (its ``base_link``) to
    be, along its x axis from its origin -- the one rule the T4 dataset and
    the trajectory log (its ``rear_axle`` record, so the T4Scenes) share, so
    the two put ``base_link`` in one place:

    1. the rig origin a driver entity offered (:func:`offer_driver_sensors`),
       the frame of the sweeps it feeds;
    2. else the ``base_link`` the running ego set
       (:func:`~autoware_carla_scenario.ego_base_link.ego_base_link`: a ROS 2
       ego's odometry, a bridged stack's ``base_link``);
    3. else *override* -- ``driver.rear_axle_offset_m``
       (:attr:`T4Settings.rear_axle_offset_m`) -- and, without one, the
       override of the T4 dataset the run is writing
       (:func:`active_recording`), so a log beside a dataset agrees with it;
    4. else from the vehicle's wheels or its box
       (:func:`~autoware_carla_scenario.driver.observation.rear_axle_offset`).
    """
    with _lock:
        offered = _driver_rear_axle
        recording = _active
    if offered is not None:
        return offered
    run_base_link = ego_base_link()
    if run_base_link is not None:
        return run_base_link
    if override is None and recording is not None:
        override = recording._rear_axle_override
    return rear_axle_offset(actor, override)


def _attribute(actor: Any, name: str) -> str:
    try:
        return str(actor.attributes.get(name, ""))
    except Exception:  # noqa: BLE001 - a missing attribute is an empty one
        return ""


def _wxyz(quat_xyzw: Any) -> tuple[float, float, float, float]:
    x, y, z, w = (float(v) for v in quat_xyzw)
    return (w, x, y, z)


def _map_offset() -> tuple[float, float, float]:
    """The loaded Lanelet2 map's MGRS and elevation offsets, or zeros: the
    trajectory log's (:func:`~autoware_carla_scenario.trajectory_recorder.map_frame_offset`)."""
    # Inside: trajectory_recorder (the map manager, orjson) is more than an
    # entity importing t4 for the driver offer needs.
    from .trajectory_recorder import map_frame_offset  # noqa: PLC0415

    offset = map_frame_offset()
    return (0.0, 0.0, 0.0) if offset is None else offset


class _FrameCamera:
    """A ``sensor.camera.rgb`` that keeps the images not yet written, by CARLA
    frame, and knows when its next one is due (:class:`FrameSchedule`, the
    rule the LiDAR's sweeps are waited for by)."""

    def __init__(self, config: CarlaCameraSensorConfig, interval_ticks: int) -> None:
        self.config = config
        self._interval_ticks = interval_ticks
        self._sensor: Optional[Any] = None
        self._frames: dict[int, npt.NDArray[np.uint8]] = {}
        self._schedule = FrameSchedule(interval_ticks, count_from_attach=True)
        self._arrived = threading.Condition()

    def attach(self, world: Any, actor: Any) -> None:
        import typesafe_carla.carla as _carla  # noqa: PLC0415

        cfg = self.config
        blueprint = world.get_blueprint_library().find(cfg.sensor_type)
        # A frame every tick is the blueprint's own sensor_tick.
        sensor_tick: Optional[float] = None
        if self._interval_ticks > 1:
            sensor_tick = sensor_tick_s(self._interval_ticks * FIXED_DELTA_SECONDS)
        configure_camera_blueprint(blueprint, cfg, sensor_tick)
        transform = _carla.Transform(
            _carla.Location(x=cfg.position_x, y=cfg.position_y, z=cfg.position_z),
            _carla.Rotation(roll=cfg.roll, pitch=cfg.pitch, yaw=cfg.yaw),
        )
        self._sensor = world.spawn_actor(blueprint, transform, attach_to=actor)
        self._sensor.listen(self._receive)

    def _receive(self, image: Any) -> None:
        """On a CARLA thread: copy the BGRA frame out of CARLA's buffer, which
        is reused, and keep it until it is written (the newest
        :data:`_FRAMES_KEPT` at most)."""
        try:
            pixels = (
                np.frombuffer(image.raw_data, dtype=np.uint8)
                .reshape(int(image.height), int(image.width), 4)
                .copy()
            )
            frame = int(image.frame)
            with self._arrived:
                self._frames[frame] = pixels
                self._schedule.keep(frame)
                for old in sorted(self._frames)[:-_FRAMES_KEPT]:
                    del self._frames[old]
                self._arrived.notify_all()
        except Exception:
            logger.exception("T4: failed to receive a camera frame")

    def wait_due(self, frame: int, deadline: float) -> None:
        """Wait, until the ``time.monotonic()`` *deadline*, for the image due
        by *frame*, if one is: an image arrives on CARLA's thread, after the
        tick.  One that does not come in time is not waited for again until
        an image comes (:meth:`FrameSchedule.miss`)."""
        with self._arrived:
            schedule = self._schedule
            schedule.start(frame)
            while schedule.due(frame):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    logger.debug("T4: no camera frame for frame %d in time", frame)
                    schedule.miss(frame)
                    return
                self._arrived.wait(remaining)

    def frames_after(self, frame: int) -> list[int]:
        """The frames of the images kept that are after *frame*, oldest first."""
        with self._arrived:
            return sorted(f for f in self._frames if f > frame)

    def awaits(self, frame: int) -> bool:
        """Whether the image of *frame* may still come: it is not kept, and
        no later one is (a later one first means it was skipped)."""
        with self._arrived:
            return frame not in self._frames and not any(
                f > frame for f in self._frames
            )

    def image_at(
        self, frame: int, timeout_s: float = 0.0
    ) -> Optional[npt.NDArray[np.uint8]]:
        """The image of *frame*, waiting up to *timeout_s* for it; ``None``
        when it does not come, or a later one came first."""
        deadline = time.monotonic() + timeout_s
        with self._arrived:
            while frame not in self._frames:
                if any(f > frame for f in self._frames):
                    return None  # skipped: a later one came first
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._arrived.wait(remaining)
            return self._frames[frame]

    @property
    def missed(self) -> bool:
        """Whether its due image did not come in time, and none has since."""
        with self._arrived:
            return self._schedule.missed >= 0

    def discard_through(self, frame: int) -> None:
        """Drop the images of *frame* and before: written, or never to be."""
        with self._arrived:
            for old in [f for f in self._frames if f <= frame]:
                del self._frames[old]

    def destroy(self) -> None:
        if self._sensor is not None:
            sensor, self._sensor = self._sensor, None
            # Destroyed even when stopping it fails (collision_events._release).
            try:
                sensor.stop()
            finally:
                sensor.destroy()


class T4Recording:
    """One run's dataset: the writer, and the sensors that feed it.

    Made by :meth:`T4Recorder.start`; :meth:`record` after every world tick
    (once the ego has had its tick), :meth:`close` when the run ends.
    """

    def __init__(
        self,
        writer_module: ModuleType,
        settings: T4Settings,
        path: Path,
        world: "carla.World",
        ego: "carla.Actor",
        start_frame: int,
        *,
        scene_name: str,
        description: str = "",
        location: str = "",
        lanelet2_path: Optional[Path] = None,
        bag_modules: Optional[tuple[ModuleType, ModuleType]] = None,
    ) -> None:
        self.path = Path(path)
        self._scene_name = scene_name
        #: The MCAP writer and its CDR encoders, when ``t4.mcap`` asks for the
        #: dataset's bag, written as it closes.
        self._bag_modules = bag_modules
        self.start_frame = int(start_frame)
        self._settings = settings
        self._ego = ego
        self._ego_id = int(ego.id)
        #: Ids of the actors seen, and whether each is annotated.
        self._seen: dict[int, bool] = {}
        #: Ids of the annotated walkers, and their velocities measured from
        #: where each stood on the frame written before: CARLA's walker
        #: controller places its walker, which then reports 0 (#924).
        self._walker_ids: set[int] = set()
        self._walkers = WalkerVelocities()
        #: World snapshots of the last ticks, by frame: a sweep (the recorder's
        #: own LiDARs', or one a driver entity feeds) can be from a tick before
        #: it is read on.  The start frame's is kept from the start: the
        #: first :meth:`record` is the tick after it, whose sweep can be the
        #: start frame's.
        self._snapshots: dict[int, Any] = {}
        #: The ego's control on each of those frames, pruned with them: a
        #: key frame's ``vehicle_state`` is that frame's, as its speed is.
        self._controls: dict[int, Any] = {}
        self._last_frame = -1
        #: The key frames written, as their index has them
        #: (:func:`~autoware_carla_scenario.t4_scene.sensors.write_frame_index`).
        self._key_frames: list[dict[str, Any]] = []
        #: The frame each fed camera's frame written last was rendered on, by
        #: logical id: a camera slower than the policy hands it that frame
        #: again, which is not written twice (#2352).
        self._camera_written: dict[str, int] = {}
        self._active = True
        self._lidars: list[tuple[CarlaLidarSensor, Any]] = []
        self._cameras: list[tuple[str, _FrameCamera]] = []
        #: Each camera's resolution, by logical id.
        self._resolutions = {
            logical_id: (cam.image_width, cam.image_height)
            for logical_id, cam in settings.cameras
        }
        #: What a driver entity fed on a frame: ``(frame, sweeps, frames)``, a
        #: sweep as ``(the frame it was taken on, points in the rig frame)``,
        #: a camera frame as ``(the frame it was rendered on, logical id, JPEG)``.
        self._fed: Optional[
            tuple[int, list[tuple[int, Any]], list[tuple[int, str, bytes]]]
        ] = None
        # The start frame's world, which no record() call is made on: a sweep
        # taken on it (fed on the next tick) is the first key frame's.
        self._keep_tick(world.get_snapshot())
        #: The world recorded, which :meth:`close` writes the camera frames
        #: still pending on.
        self._world = world

        with _lock:
            driver_rear_axle = _driver_rear_axle
        self.fed_by_driver = driver_rear_axle is not None
        #: ``driver.rear_axle_offset_m``, which the trajectory log takes too
        #: while this dataset is the run's (:func:`ego_rear_axle`).
        self._rear_axle_override = settings.rear_axle_offset_m
        self._rear_axle = ego_rear_axle(ego, settings.rear_axle_offset_m)

        # Before the writer makes the dataset's directory: a lens with no
        # OpenCV model is refused with nothing on disk (#1686).
        camera_models = self._camera_models()

        started = time.time()
        self._epoch_us = int(started * 1e6)
        captured = datetime.fromtimestamp(started, tz=timezone.utc)
        # Whatever fails from here on leaves no unfinished dataset behind: the
        # directory goes, unless it was there before (it is then not ours).
        # So does one :meth:`close` cannot finish.
        existed = self.path.exists()
        self._existed = existed
        try:
            self._start_writer(
                writer_module,
                world,
                ego,
                camera_models,
                scene_name=scene_name,
                description=description,
                location=location,
                lanelet2_path=lanelet2_path,
                date_captured=captured.strftime("%Y-%m-%d-%H-%M-%S"),
            )
        except BaseException:
            if not existed:
                shutil.rmtree(self.path, ignore_errors=True)
            raise
        logger.info(
            "T4 dataset: %d LiDAR(s) and %d camera(s) %s, every %d tick(s) -> %s",
            len(settings.lidars),
            len(settings.cameras),
            "fed by the driver policy's" if self.fed_by_driver else "on the ego",
            settings.interval_ticks,
            self.path,
        )

    def _start_writer(
        self,
        writer_module: ModuleType,
        world: "carla.World",
        ego: "carla.Actor",
        camera_models: list[tuple[list[list[float]], list[float]]],
        *,
        scene_name: str,
        description: str,
        location: str,
        lanelet2_path: Optional[Path],
        date_captured: str,
    ) -> None:
        """Make the writer, give it the map and the channels, and put the
        sensors on an ego that has none of its own."""
        self._writer: Any = writer_module.T4Writer(
            self.path / _VERSION,
            scene_name=scene_name,
            scene_description=description,
            logfile=f"{scene_name}.log",
            vehicle=str(ego.type_id),
            date_captured=date_captured,
            location=location,
            token_seed=f"{scene_name}@{self._epoch_us}",
            map_offset=_map_offset(),
            rear_axle_offset_m=self._rear_axle,
            max_distance_m=self._settings.max_distance_m,
            jpeg_quality=self._settings.jpeg_quality,
            workers=self._settings.workers,
        )
        if lanelet2_path is not None and Path(lanelet2_path).is_file():
            self._writer.add_lanelet2_map(Path(lanelet2_path))
            from .coordinate.projection import PROJECTOR_INFO_FILENAME  # noqa: PLC0415
            from .maps.resolver import projector_info_path  # noqa: PLC0415

            # Only the descriptor the run read the map with (a link out of
            # the map directory is ignored there, and so here).
            info = projector_info_path(Path(lanelet2_path).parent)
            if info is not None:
                shutil.copy(
                    info, self.path / _VERSION / "map" / PROJECTOR_INFO_FILENAME
                )

        self._declare_sensors(camera_models)
        if not self.fed_by_driver:
            self._attach_sensors(world, ego)

    def _camera_models(self) -> list[tuple[list[list[float]], list[float]]]:
        """Each camera's ``(intrinsic, distortion)``, in the order of
        ``settings.cameras``: its pinhole, or OpenCV's rational model fitted
        to its F-theta lens."""
        models: list[tuple[list[list[float]], list[float]]] = []
        lenses = dict(self._settings.lenses)
        for logical_id, cam in self._settings.cameras:
            intrinsic: list[list[float]] = cam.intrinsic_matrix.tolist()
            distortion = [0.0, 0.0, 0.0, 0.0, 0.0]
            lens = lenses.get(logical_id)
            if lens is not None:
                intrinsic, distortion, mean_px, max_px = opencv_of_ftheta(
                    lens, cam.image_width, cam.image_height
                )
                logger.info(
                    "T4: camera %s is an F-theta lens; written as OpenCV's rational "
                    "model fitted to it (%.3f px on average, %.2f px at most)",
                    logical_id,
                    mean_px,
                    max_px,
                )
            models.append((intrinsic, distortion))
        return models

    def _declare_sensors(
        self, camera_models: list[tuple[list[list[float]], list[float]]]
    ) -> None:
        """Declare the channels: the LiDARs' cloud in the ego's frame, and each
        camera's optical frame on the ego with its model (*camera_models*, of
        :meth:`_camera_models`)."""
        # Inside: the t4_scene package loads its converter (protobuf,
        # Lanelet2), which an entity importing t4 for the driver offer does
        # not need; a recording that starts does not mind.
        from .t4_scene.frames import xyz as _xyz  # noqa: PLC0415

        if self._settings.lidars:
            self._writer.add_sensor(
                LIDAR_CHANNEL, "lidar", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
            )
        for (logical_id, cam), (intrinsic, distortion) in zip(
            self._settings.cameras, camera_models
        ):
            body = sensor_pose_in_rig(
                cam.position_x,
                cam.position_y,
                cam.position_z,
                cam.roll,
                cam.pitch,
                cam.yaw,
                self._rear_axle,
            )
            optical = body_to_optical(body)
            self._writer.add_sensor(
                camera_channel(logical_id),
                "camera",
                _xyz(optical.position.tolist()),
                _wxyz(optical.quat_xyzw),
                camera_intrinsic=intrinsic,
                camera_distortion=distortion,
            )

    def _attach_sensors(self, world: "carla.World", ego: "carla.Actor") -> None:
        """Put the driver policy's sensors on an ego that has none of its own."""
        interval = self._settings.interval_ticks
        try:
            for cfg in self._settings.lidars:
                mount = sensor_pose_in_rig(
                    cfg.position_x,
                    cfg.position_y,
                    cfg.position_z,
                    cfg.roll,
                    cfg.pitch,
                    cfg.yaw,
                    self._rear_axle,
                )
                # The driver LiDAR's logical id, as the driver entity gives
                # it, keeps its weather noise apart from the others' (#2018).
                lidar = CarlaLidarSensor(
                    cfg,
                    sweep_interval_s=interval * FIXED_DELTA_SECONDS,
                    sensor_id=str(getattr(cfg, "logical_id", "")),
                )
                lidar.attach(world, ego)
                self._lidars.append((lidar, mount))
            for logical_id, cam in self._settings.cameras:
                camera = _FrameCamera(cam, interval)
                camera.attach(world, ego)
                self._cameras.append((camera_channel(logical_id), camera))
        except Exception:
            self._destroy_sensors()
            raise

    @property
    def active(self) -> bool:
        """Whether frames are still being recorded."""
        return self._active

    @property
    def frames(self) -> int:
        """The key frames recorded so far."""
        return int(self._writer.frames)

    # -- What a driver entity feeds -----------------------------------------

    def _fed_for(
        self, frame: int
    ) -> tuple[int, list[tuple[int, Any]], list[tuple[int, str, bytes]]]:
        if self._fed is None or self._fed[0] != frame:
            self._fed = (frame, [], [])
        return self._fed

    def feed_lidar(
        self, frame: int, points_in_rig: Any, *, taken_on: Optional[int] = None
    ) -> None:
        """A sweep the driver policy got on *frame*: ``[N, 4]`` float32 in the
        rig frame (the ego's ``base_link``).

        *taken_on* is the frame the sweep was taken on (*frame* by default): a
        LiDAR sweeps once a policy step, so the policy can be handed a sweep
        from a tick before.  The sample is then that frame's -- its ego pose
        and boxes -- as with the recorder's own LiDARs (#950).
        """
        if self._active:
            self._fed_for(frame)[1].append(
                (frame if taken_on is None else int(taken_on), points_in_rig)
            )

    def feed_camera_jpeg(
        self,
        frame: int,
        logical_id: str,
        jpeg: bytes,
        *,
        taken_on: Optional[int] = None,
    ) -> None:
        """A camera frame the driver policy got on *frame*, as it got it.

        *taken_on* is the frame it was rendered on (*frame* by default): a
        camera slower than the policy, or one whose frames fall on the other
        ticks, hands the policy a frame from a tick before.  Without a LiDAR
        it is then written on that frame's ego pose and boxes; with one, on
        the key frame of the step's sweep (#951, :meth:`_record_fed`).
        """
        if self._active:
            self._fed_for(frame)[2].append(
                (frame if taken_on is None else int(taken_on), logical_id, jpeg)
            )

    # -- Every tick -----------------------------------------------------------

    def record(self, world: "carla.World") -> None:
        """Record the tick the world was just stepped to, when it completes a
        key frame; an error stops the dataset (logged), never the run."""
        if not self._active:
            return
        try:
            self._record(world)
        except Exception:
            logger.exception("T4 dataset: recording stopped (%s)", self.path)
            self._active = False

    def _keep_tick(self, snapshot: Any) -> int:
        """Keep *snapshot* and the ego's control on its frame, drop those
        older than two intervals, and return the frame."""
        frame = int(snapshot.frame)
        self._snapshots[frame] = snapshot
        try:
            self._controls[frame] = self._ego.get_control()
        except Exception:  # noqa: BLE001 - a gone ego has none
            self._controls.pop(frame, None)
        horizon = frame - 2 * self._settings.interval_ticks
        for old in [f for f in self._snapshots if f < horizon]:
            del self._snapshots[old]
            self._controls.pop(old, None)
        return frame

    def _record(self, world: "carla.World") -> None:
        self._world = world
        frame = self._keep_tick(world.get_snapshot())
        if self.fed_by_driver:
            self._record_fed(world, frame)
            return

        if not self._lidars:
            self._record_cameras(world, frame)
            return
        key_frame: Optional[int] = None
        sweeps: list[tuple[int, Any, Any]] = []
        for lidar, mount in self._lidars:
            sweep = lidar.latest_sweep(frame)
            if sweep is not None and sweep[0] > self._last_frame:
                sweeps.append((sweep[0], sweep[1], mount))
                key_frame = sweep[0] if key_frame is None else min(key_frame, sweep[0])
        if key_frame is None or key_frame < self.start_frame:
            return
        key_snapshot = self._snapshots.get(key_frame)
        if key_snapshot is None:
            logger.debug("T4 dataset: no snapshot of frame %d; skipped", key_frame)
            return
        self._last_frame = key_frame
        # A LiDAR whose sweep is later than the key frame's joins the next one.
        points = [
            lidar_points_to_rig(raw, mount)
            for f, raw, mount in sweeps
            if f == key_frame
        ]
        raw_frames = []
        for channel, camera in self._cameras:
            image = camera.image_at(key_frame, _FRAME_TIMEOUT_S)
            camera.discard_through(key_frame)
            if image is None:
                logger.debug("T4 dataset: no %s frame for frame %d", channel, key_frame)
            else:
                raw_frames.append((channel, image))
        self._write_frame(world, key_frame, key_snapshot, points, [], raw_frames)

    def _record_cameras(self, world: "carla.World", frame: Optional[int]) -> None:
        """Cameras alone: write every key frame the first camera's images make
        that is after the one written last, oldest first, as of the tick
        *frame* (``None``: the recording closes).

        Each camera's image due by *frame* is waited for first, as a LiDAR's
        sweep is (:meth:`_FrameCamera.wait_due`): images arrive on CARLA's
        thread, and two can land between two ticks (one late), which are then
        both written.  A key frame waits for every camera's image of it
        until the next key frame is due (an interval later), and is then
        written with those that came; one whose image a camera skipped (a
        later one came first) is written without it.  When the recording
        closes, what is left is written, the missing images waited for up to
        :data:`_FRAME_TIMEOUT_S` in all -- but not from a camera whose due
        image did not come in time already.  A key frame whose snapshot is gone
        is skipped.
        """
        cameras = [camera for _, camera in self._cameras]
        deadline = time.monotonic() + _FRAME_TIMEOUT_S
        if frame is not None:
            for camera in cameras:
                camera.wait_due(frame, deadline)
        interval = self._settings.interval_ticks
        after = max(self._last_frame, self.start_frame - 1)
        for key_frame in cameras[0].frames_after(after):
            if frame is not None and frame < key_frame + interval:
                if any(camera.awaits(key_frame) for camera in cameras):
                    # Not every camera's image yet: it may still come.
                    return
            key_snapshot = self._snapshots.get(key_frame)
            if key_snapshot is None:
                logger.debug("T4 dataset: no snapshot of frame %d; skipped", key_frame)
                for camera in cameras:
                    camera.discard_through(key_frame)
                continue
            raw_frames = []
            for channel, camera in self._cameras:
                # Only when closing is it still waited for, and not from a
                # camera that missed its due image already; on a tick it is
                # given up an interval on.
                timeout = 0.0
                if frame is None and not camera.missed:
                    timeout = max(deadline - time.monotonic(), 0.0)
                image = camera.image_at(key_frame, timeout)
                camera.discard_through(key_frame)
                if image is None:
                    logger.debug(
                        "T4 dataset: no %s frame for frame %d", channel, key_frame
                    )
                else:
                    raw_frames.append((channel, image))
            self._last_frame = key_frame
            self._write_frame(world, key_frame, key_snapshot, [], [], raw_frames)

    def _record_fed(self, world: "carla.World", frame: int) -> None:
        """Write what a driver entity fed on *frame*, on the frame its sweeps
        were taken on, as :meth:`_record` does the recorder's own LiDARs'.

        The key frame is the oldest fed sweep's; without a sweep, the oldest
        camera frame's (*frame* when none has a snapshot).  When everything
        fed is dropped, nothing is written, and the frame written last stays
        the last.  A sweep taken later joins
        nothing, as a LiDAR's on another tick of the interval does not.  A
        camera frame rendered on another tick than the key frame's goes on the
        key frame all the same, the step's sample: the writer stamps a sample's
        data with the sample's time, and a camera faster than the LiDAR, or on
        the other ticks of its interval, would otherwise never be written
        (#951).  It is at most a policy step off.  A sweep or camera frame
        from before the recording started or not after the key frame written
        last (a sweep fed again, #2362), or a sweep whose frame has no
        snapshot, is dropped, and the frame written without it; so is a
        camera frame not after that camera's frame written last, which a
        camera slower than the policy hands it again (#2352).
        """
        fed, self._fed = self._fed, None
        if fed is None or fed[0] != frame or frame < self.start_frame:
            return
        # Which of it is written, and on which key frame, is the checked
        # t4_settings's (#2355); what is logged and applied is here.
        sweep_fates, image_fates, key_frame = fed_key_frame(
            frame,
            [taken_on for taken_on, _ in fed[1]],
            [(taken_on, logical_id) for taken_on, logical_id, _ in fed[2]],
            set(self._snapshots),
            self.start_frame,
            self._last_frame,
            self._camera_written,
        )
        for (taken_on, _), fate in zip(fed[1], sweep_fates):
            if fate == FED_NOT_NEW:
                # The sweep a driver entity feeds again on every tick until
                # the LiDAR's next one (#2362).
                logger.debug(
                    "T4 dataset: %s taken on frame %d, fed on frame %d, is not after "
                    "frame %d; dropped",
                    "a sweep",
                    taken_on,
                    frame,
                    max(self.start_frame - 1, self._last_frame),
                )
            elif fate == FED_NO_SNAPSHOT:
                logger.debug(
                    "T4 dataset: no snapshot of frame %d for %s fed on frame %d; "
                    "dropped",
                    taken_on,
                    "a sweep",
                    frame,
                )
        for (taken_on, logical_id, _), fate in zip(fed[2], image_fates):
            if fate == FED_NOT_NEW:
                logger.debug(
                    "T4 dataset: %s taken on frame %d, fed on frame %d, is not after "
                    "frame %d; dropped",
                    f"a {logical_id} frame",
                    taken_on,
                    frame,
                    max(self.start_frame - 1, self._last_frame),
                )
            elif fate == FED_REPEATED:
                logger.debug(
                    "T4 dataset: a %s frame taken on frame %d, fed on frame %d, is "
                    "not after its frame written last (frame %d); dropped",
                    logical_id,
                    taken_on,
                    frame,
                    self._camera_written[logical_id],
                )
        if FED_KEPT not in sweep_fates and FED_KEPT not in image_fates:
            # Everything fed was dropped (a camera slower than the policy
            # hands it the frame written already): a sample without sensor
            # data is no key frame, as the recorder's own sensors never make
            # one.  The next step's frame may still be written.
            logger.debug(
                "T4 dataset: nothing fed on frame %d can be written; no key frame",
                frame,
            )
            return
        if key_frame < 0:
            return
        points_on_key = [
            points for (_, points), fate in zip(fed[1], sweep_fates) if fate == FED_KEPT
        ]
        later = sweep_fates.count(FED_LATER)
        if later:
            logger.debug(
                "T4 dataset: %d sweep(s) fed on frame %d not taken on frame %d; "
                "dropped",
                later,
                frame,
                key_frame,
            )
        images = [image for image, fate in zip(fed[2], image_fates) if fate == FED_KEPT]
        for taken_on, logical_id, _ in images:
            if taken_on != key_frame:
                logger.debug(
                    "T4 dataset: %s's frame rendered on frame %d written on "
                    "frame %d",
                    logical_id,
                    taken_on,
                    key_frame,
                )
        jpegs_on_key = [(logical_id, jpeg) for _, logical_id, jpeg in images]
        self._last_frame = key_frame
        for taken_on, logical_id, _ in images:
            self._camera_written[logical_id] = taken_on
        self._write_frame(
            world,
            key_frame,
            self._snapshots[key_frame],
            points_on_key,
            jpegs_on_key,
            [],
            {
                camera_channel(logical_id): taken_on
                for taken_on, logical_id, _ in images
            },
        )

    def _write_frame(
        self,
        world: "carla.World",
        frame: int,
        snapshot: Any,
        points: list[Any],
        jpegs: list[tuple[str, bytes]],
        raw_frames: list[tuple[str, Any]],
        rendered_on: Optional[dict[str, int]] = None,
    ) -> None:
        """Write key frame *frame*: the ego's pose on *snapshot*, the boxes
        around it, the sweeps and camera frames, and the ego's controls.
        *rendered_on* is the frame each channel's camera frame was rendered
        on; the recorder's own are the key frame's.

        The writer cannot drop a frame once it is begun: ``end_frame()``
        commits the sample, with whatever it was given by then.  So all that
        reads the world (the new actors looked up and registered, the boxes,
        the walkers' velocities, the ego's control) and all the writer would
        refuse that can be told beforehand (a box with a NaN position, or a
        non-finite position or velocity when every road user is annotated; a camera frame
        that is not a JPEG) comes before ``begin_frame_carla()``: a failure
        there begins no frame, and the dataset stops on the samples written
        (#2802).  Between begin and end the sensor data goes first, so a
        writer call that still fails -- a box the writer refuses for a reason
        not checked here (a non-finite velocity within
        ``t4.max_distance_m``) -- leaves a sample that has its sensor data,
        as every sample does.  What remains is the first sensor call itself
        failing (an image the writer cannot take), which commits a sample
        with no sensor data.
        """
        ego = snapshot.find(self._ego_id)
        if ego is None:
            return
        writer = self._writer
        tf, v = ego.get_transform(), ego.get_velocity()
        w, a = ego.get_angular_velocity(), ego.get_acceleration()
        loc, rot = tf.location, tf.rotation
        timestamp_us = self._epoch_us + int(
            round((frame - self.start_frame) * FIXED_DELTA_SECONDS * 1e6)
        )
        pose = (loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw)
        velocity = (v.x, v.y, v.z)
        angular = (w.x, w.y, w.z)
        acceleration = (a.x, a.y, a.z)
        boxes = self._boxes(world, snapshot)
        # CARLA's intensity is 0-1, T4's 0-255: scaled here, where the
        # recorder's own sweeps and the fed ones both pass, once.
        clouds = [t4_lidar_points(cloud) for cloud in points]
        camera_jpegs: list[tuple[str, bytes, int, int]] = []
        for logical_id, jpeg in jpegs:
            resolution = self._resolutions.get(logical_id)
            if resolution is None:
                continue
            if bytes(jpeg[:2]) != _JPEG_SOI:
                raise ValueError(f"camera {logical_id!r}'s frame is not a JPEG")
            camera_jpegs.append(
                (camera_channel(logical_id), jpeg, resolution[0], resolution[1])
            )
        state = self._vehicle_state(
            frame, float(np.sqrt(v.x * v.x + v.y * v.y + v.z * v.z))
        )
        # Writer calls only, from here to end_frame().
        writer.begin_frame_carla(timestamp_us, pose, velocity, angular, acceleration)
        self._key_frames.append(
            {
                "frame": frame,
                "timestamp_us": timestamp_us,
                "cameras": rendered_on or {channel: frame for channel, _ in raw_frames},
            }
        )
        try:
            for cloud in clouds:
                writer.add_lidar(LIDAR_CHANNEL, cloud)
            for channel, jpeg, width, height in camera_jpegs:
                writer.add_camera_jpeg(channel, jpeg, width, height)
            for channel, image in raw_frames:
                writer.add_camera(channel, image, "bgra")
            if boxes is not None:
                writer.add_carla_boxes(boxes[0], boxes[1])
            if state is not None:
                writer.add_vehicle_state(**state)
        finally:
            writer.end_frame()

    def _boxes(self, world: "carla.World", snapshot: Any) -> Optional[tuple[Any, Any]]:
        """The vehicles' and pedestrians' states on *snapshot*, as the
        writer's ``add_carla_boxes()`` takes them (ids, and one row of nine
        states each), which it turns into boxes in the map frame; ``None``
        when there is none.  It looks up and registers the actors new on
        *snapshot*, and so is called before the frame is begun
        (:meth:`_write_frame`).

        An actor parked out of the world (a hidden spawn, a trajectory entity
        before its start: ``HIDDEN_BELOW_M`` or more below the ground) is
        not on the scene and gets no box, whatever ``t4.max_distance_m``
        (#908).  It is registered all the same: the writer keys its instance
        by the actor id and writes only instances with boxes, so one revealed
        later is one instance from the frame it appears, and one hidden again
        has no box while it is away, as one out of range.

        A walker's velocity is measured from where it stood on the frame
        written before (:class:`~.kinematics.walker_motion.WalkerVelocities`):
        one walking on CARLA's walker controller reports 0 (#924).  Every
        other actor's is what CARLA reports.

        Raises:
            ValueError: A box the writer would refuse whatever its distance:
                one with a NaN position, or, when every road user is
                annotated (``t4.max_distance_m: null``), one with a position
                or velocity that is not finite.
        """
        seen = self._seen
        new = [s.id for s in snapshot if s.id not in seen]
        if new:
            for actor in world.get_actors(new):
                seen[int(actor.id)] = self._register(actor)
            for actor_id in new:  # gone before it could be looked up
                seen.setdefault(int(actor_id), False)
        elapsed = float(snapshot.timestamp.elapsed_seconds)
        walkers = self._walker_ids
        ids: list[int] = []
        rows: list[tuple[float, ...]] = []
        for s in snapshot:
            if not seen.get(s.id):
                continue
            tf = s.get_transform()
            loc, rot = tf.location, tf.rotation
            if s.id in walkers:
                # Read while hidden too, so a walker brought in is no walk.
                v = self._walkers.walker(s, elapsed, loc)
            else:
                v = s.get_velocity()
            if loc.z < HIDDEN_BELOW_M:
                continue
            ids.append(s.id)
            rows.append(
                (loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw, v.x, v.y, v.z)
            )
        if not ids:
            return None
        states = np.asarray(rows, dtype=np.float64).reshape(-1, 9)
        # The writer (autoware_carla_scenario_t4 0.1.1) drops the boxes beyond
        # t4.max_distance_m before it checks the rest, from a point of its own:
        # a NaN position is never beyond. Rotations are never refused.
        refused = np.isnan(states[:, 0:3]).any(axis=1)
        if self._settings.max_distance_m is None:
            refused |= ~np.isfinite(states[:, [0, 1, 2, 6, 7, 8]]).all(axis=1)
        if refused.any():
            index = int(np.flatnonzero(refused)[0])
            raise ValueError(
                f"actor {ids[index]}'s box is not finite: position "
                f"{states[index, 0:3].tolist()}, velocity {states[index, 6:9].tolist()}"
            )
        return np.asarray(ids, dtype=np.uint64), states

    def _register(self, actor: Any) -> bool:
        """Register *actor* with the writer when it is annotated: a vehicle or
        pedestrian other than the ego."""
        type_id = str(actor.type_id)
        if int(actor.id) == self._ego_id or not type_id.startswith(_ANNOTATED_KINDS):
            return False
        try:
            wheels = int(_attribute(actor, "number_of_wheels") or 0)
        except ValueError:
            wheels = 0
        if is_walker(actor):
            self._walker_ids.add(int(actor.id))
        box = actor.bounding_box
        role = _attribute(actor, "role_name")
        self._writer.register_actor(
            int(actor.id),
            category_of(type_id, _attribute(actor, "base_type"), wheels),
            (box.location.x, -box.location.y, box.location.z),
            (2.0 * box.extent.y, 2.0 * box.extent.x, 2.0 * box.extent.z),
            f"{role or type_id}#{actor.id}",
        )
        return True

    def _vehicle_state(self, frame: int, speed: float) -> Optional[dict[str, Any]]:
        """The ego's pedals and steering on key frame *frame*, beside its
        *speed* there, as the writer's ``add_vehicle_state()`` takes them;
        ``None`` for a gone ego.  Read before the frame is begun
        (:meth:`_write_frame`)."""
        control = self._controls.get(frame)
        if control is None:
            # Every written key frame has its snapshot, so its control too,
            # unless reading it failed then; the live control is the closest
            # left (a tick or two late), and none at all for a gone ego.
            try:
                control = self._ego.get_control()
            except Exception:  # noqa: BLE001 - a gone ego has none
                return None
        return {
            "accel_pedal": 100.0 * float(control.throttle),
            "brake_pedal": 100.0 * float(control.brake),
            # CARLA steers right for positive; the frame is left-positive.
            "steer_pedal": -100.0 * float(control.steer),
            "shift_state": "REVERSE" if bool(control.reverse) else "FORWARD",
            "speed": speed,
        }

    def _destroy_sensors(self) -> None:
        for lidar, _ in self._lidars:
            try:
                lidar.destroy()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning("T4 dataset: destroying a LiDAR failed", exc_info=True)
        for channel, camera in self._cameras:
            try:
                camera.destroy()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning(
                    "T4 dataset: destroying %s failed", channel, exc_info=True
                )
        self._lidars = []
        self._cameras = []

    def close(self) -> Optional[Path]:
        """Remove the recorder's sensors and finish the dataset; its path, or
        ``None`` when it holds nothing or could not be finished (logged)."""
        global _active
        with _lock:
            if _active is self:
                _active = None
        try:
            if self._active and self._cameras and not self._lidars:
                # The key frames whose images came after the last tick, or
                # with it: written before the sensors go, as a record() would
                # have.  It can wait, so whatever stops it (an interrupt too)
                # still leaves the sensors destroyed and the dataset finished.
                try:
                    self._record_cameras(self._world, None)
                except Exception:
                    logger.exception("T4 dataset: recording stopped (%s)", self.path)
        finally:
            finished = self._finish()
        return finished

    def _finish(self) -> Optional[Path]:
        """:meth:`close`'s end: the sensors destroyed and the dataset finished."""
        self._active = False
        self._destroy_sensors()
        self._snapshots = {}
        self._controls = {}
        self._fed = None
        self._walkers.clear()
        try:
            summary = self._writer.finish()
        except Exception as error:  # noqa: BLE001 - best effort, like the log
            logger.warning("T4 dataset: not written to %s: %s", self.path, error)
            # No unfinished dataset left behind (a run with no key frame),
            # unless the directory was there before the recording.
            if not self._existed:
                shutil.rmtree(self.path, ignore_errors=True)
            return None
        logger.info(
            "T4 dataset: %d frame(s), %d box(es) of %d road user(s) written to %s",
            summary["samples"],
            summary["sample_annotations"],
            summary["instances"],
            self.path,
        )
        try:
            from .t4_scene.sensors import write_frame_index  # noqa: PLC0415

            write_frame_index(self.path, self._rear_axle, self._key_frames)
        except Exception:  # noqa: BLE001 - best effort, like the dataset
            logger.warning(
                "T4 dataset: the frame index of %s was not written; its sensor "
                "data cannot go into a T4Scene",
                self.path,
                exc_info=True,
            )
        if self._bag_modules is not None:
            # From the finished dataset, so the bag holds what it does.
            bag = write_bag(self.path / _VERSION, self._scene_name, self._bag_modules)
            if bag is not None:
                logger.info("T4 MCAP bag written to %s", bag)
        return self.path


class T4Recorder:
    """Writes each run of a batch as a T4 dataset (``t4.enabled``).

    Args:
        settings: The sensors and the rate (:meth:`T4Settings.from_driver`).
        writer: The writer package; imported (:func:`require_writer`) when
            None.

    Raises:
        T4UnavailableError: The writer is not installed.
    """

    def __init__(
        self, settings: T4Settings, writer: Optional[ModuleType] = None
    ) -> None:
        self.settings = settings
        self._writer = writer if writer is not None else require_writer()
        #: The MCAP writer and its CDR encoders, when the bag is asked for.
        self._bag_modules: Optional[tuple[ModuleType, ModuleType]] = None
        if settings.mcap:
            try:
                self._bag_modules = require_bag_writer()
            except BagUnavailableError as error:
                raise T4UnavailableError(str(error)) from error

    def start(
        self,
        directory: Path,
        stem: str,
        world: "carla.World",
        ego: "carla.Actor",
        start_frame: int,
        description: str = "",
        location: str = "",
        lanelet2_path: Optional[Path] = None,
    ) -> Optional[T4Recording]:
        """Start ``{directory}/{stem}.t4`` from CARLA frame *start_frame* (the
        scenario clock's start), fed by the ego's driver policy or with sensors
        of its own on *ego*; ``None``, with a warning, when it cannot start."""
        global _active
        try:
            recording = T4Recording(
                self._writer,
                self.settings,
                dataset_path(directory, stem),
                world,
                ego,
                start_frame,
                scene_name=stem,
                description=description,
                location=location,
                lanelet2_path=lanelet2_path,
                bag_modules=self._bag_modules,
            )
        except Exception:
            logger.exception(
                "T4 dataset: could not start %s", dataset_path(directory, stem)
            )
            return None
        with _lock:
            _active = recording
        return recording
