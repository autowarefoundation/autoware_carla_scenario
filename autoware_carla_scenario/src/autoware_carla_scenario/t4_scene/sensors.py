"""The sensor data of a T4Scene: LiDAR sweeps and camera images (docs/t4_scene.md).

A trajectory log holds no sensor data; the run's T4 dataset does
(``t4.enabled``, :mod:`autoware_carla_scenario.t4`).  :func:`read_run_sensors`
finds the dataset's sweeps and images and the CARLA frame each was taken on,
and :func:`fill_sensors` puts them on the rows of a scene converted from the
run's log.  A live scene (:mod:`.live`) writes the images the driver policy is
sent with the same :class:`CameraModel` and :func:`camera_message`.

The dataset stamps a sample's data with the sample's wall-clock time, even a
camera frame rendered on another tick, so the frames come from the index the
recording writes beside it, ``{stem}.t4.frames.json``
(:func:`write_frame_index`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import numpy.typing as npt
from t4scene.protobuf import common_pb2 as common
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.protobuf.arrays import array_from_proto

from ..atomic_file import write_text_atomically
from ..constants import FIXED_DELTA_SECONDS
from ..run_outputs import T4_FRAMES_SUFFIX
from .arrays import numeric_array

if TYPE_CHECKING:
    from ..driver.base import DriverCameraConfig

__all__ = [
    "MAX_SENSOR_BYTES",
    "CameraModel",
    "RunSensors",
    "SensorDataTooLargeError",
    "camera_message",
    "driver_camera_model",
    "fill_sensors",
    "frame_index_path",
    "read_run_sensors",
    "write_frame_index",
]

_TICK_NS = round(FIXED_DELTA_SECONDS * 1e9)
_INDEX_VERSION = 1
#: The columns of a dataset's sweep, as the contract's: x, y, z, intensity and
#: one whose meaning is the source's (the dataset's ring, -1: CARLA has none).
_SWEEP_COLUMNS = 5
#: The most sensor data a scene is given.  A serialized Protobuf message is
#: under 2 GiB; what is left is for the rest of the scene.
MAX_SENSOR_BYTES = 2**31 - 128 * 1024 * 1024


class SensorDataTooLargeError(ValueError):
    """A scene's sweeps and images do not fit in one Protobuf message."""


# -- cameras --------------------------------------------------------------------


@dataclass(frozen=True)
class CameraModel:
    """A camera as the contract calibrates one.

    Attributes:
        name: Its channel in the T4 dataset (``CAMERA_FRONT_WIDE_120FOV``).
        rotation: ``(3, 3)``, its optical axes (x right, y down, z forward)
            to the ego's (``base_link``).
        translation: ``(3,)``, where it is on the ego, metres.
        intrinsics: ``(3, 3)``, at its images' resolution; ``None`` for a lens
            OpenCV's model cannot hold.
        distortion: OpenCV's coefficients; ``None`` with the intrinsics.
    """

    name: str
    rotation: npt.NDArray[np.float64]
    translation: npt.NDArray[np.float64]
    intrinsics: Optional[npt.NDArray[np.float64]]
    distortion: Optional[npt.NDArray[np.float64]]


def driver_camera_model(
    camera: "DriverCameraConfig", rear_axle_offset_m: float
) -> CameraModel:
    """The model of a driver camera on an ego whose ``base_link`` is
    *rear_axle_offset_m* from its origin: the one the T4 dataset calibrates.
    A lens with no OpenCV model leaves the intrinsics out."""
    from carla_driver_interface.geometry import body_to_optical  # noqa: PLC0415

    from ..driver.observation import sensor_pose_in_rig  # noqa: PLC0415
    from ..t4_settings import camera_channel, opencv_of_ftheta  # noqa: PLC0415

    optical = body_to_optical(
        sensor_pose_in_rig(
            camera.position_x,
            camera.position_y,
            camera.position_z,
            camera.roll,
            camera.pitch,
            camera.yaw,
            rear_axle_offset_m,
        )
    )
    intrinsics: Optional[npt.NDArray[np.float64]]
    distortion: Optional[npt.NDArray[np.float64]]
    if camera.lens is None:
        intrinsics = np.asarray(
            camera.to_sensor_config().intrinsic_matrix, dtype=np.float64
        )
        distortion = np.zeros(5)
    else:
        try:
            matrix, coefficients, _, _ = opencv_of_ftheta(
                camera.lens, camera.image_width, camera.image_height
            )
            intrinsics, distortion = np.array(matrix), np.array(coefficients)
        except ValueError:
            intrinsics = distortion = None
    return CameraModel(
        name=camera_channel(camera.logical_id),
        rotation=np.asarray(optical.rotation_matrix, dtype=np.float64),
        translation=np.asarray(optical.position, dtype=np.float64),
        intrinsics=intrinsics,
        distortion=distortion,
    )


def _matrix3x3(values: npt.NDArray[np.float64]) -> common.Matrix3x3:
    return common.Matrix3x3(
        **{f"m{r}{c}": float(values[r, c]) for r in range(3) for c in range(3)}
    )


def camera_message(
    model: CameraModel,
    image_rgb: Optional[npt.NDArray[np.uint8]] = None,
    timestamp_ns: Optional[int] = None,
) -> pb.Camera:
    """*model* with the ``(H, W, 3)`` RGB image it took at *timestamp_ns*, or
    calibrated alone when it has none."""
    message = pb.Camera(
        name=model.name,
        camera2ego_rotation=_matrix3x3(model.rotation),
        camera2ego_translation=common.Vector3(
            x=float(model.translation[0]),
            y=float(model.translation[1]),
            z=float(model.translation[2]),
        ),
    )
    if model.intrinsics is not None:
        message.intrinsics.CopyFrom(_matrix3x3(model.intrinsics))
    if model.distortion is not None:
        message.distortion.CopyFrom(numeric_array(model.distortion, "f8"))
    if image_rgb is not None:
        message.image.CopyFrom(numeric_array(image_rgb, "u1"))
        if timestamp_ns is not None:
            message.timestamp_ns = int(timestamp_ns)
    return message


# -- the frame index of a T4 dataset --------------------------------------------


def frame_index_path(dataset: Path) -> Path:
    """The frame index of the T4 dataset ``{stem}.t4``: ``{stem}.t4.frames.json``."""
    return dataset.with_name(dataset.name.removesuffix(".t4") + T4_FRAMES_SUFFIX)


def write_frame_index(
    dataset: Path, rear_axle_offset_m: float, key_frames: Sequence[Mapping[str, Any]]
) -> None:
    """Write which CARLA frames the data of *dataset* was taken on.

    Each of *key_frames* has the ``frame`` its sample (and its sweep) is of,
    the sample's ``timestamp_us`` and, by channel, the frame each of its
    ``cameras``' images was rendered on.
    """
    write_text_atomically(
        frame_index_path(dataset),
        json.dumps(
            {
                "version": _INDEX_VERSION,
                "rear_axle_offset_m": rear_axle_offset_m,
                "frames": list(key_frames),
            }
        ),
    )


# -- reading a run's sensor data ------------------------------------------------


@dataclass(frozen=True)
class _Image:
    path: Path
    width: int
    height: int


@dataclass(frozen=True)
class RunSensors:
    """A run's sensor data on disk, by the CARLA frame it was taken on.

    Attributes:
        rear_axle_offset_m: Where the ``base_link`` it is relative to is from
            the ego's origin.
        sweeps: Each LiDAR sweep's file; ``None`` when not asked for.
        cameras: The cameras, in the dataset's order; ``None`` when not asked
            for.
        images: Each camera's images, by its name.
    """

    rear_axle_offset_m: float
    sweeps: Optional[Mapping[int, Path]] = None
    cameras: Optional[Sequence[CameraModel]] = None
    images: Mapping[str, Mapping[int, _Image]] = field(default_factory=dict)


def read_run_sensors(
    dataset: Path, *, lidar: bool = True, cameras: bool = True
) -> RunSensors:
    """Find the sensor data of the run whose T4 dataset is *dataset*
    (``{stem}.t4``); no sweep or image is read yet.

    Raises:
        ValueError: If there is no dataset or frame index there, one is not
            what a run writes, or the dataset has no LiDAR or camera asked for.
    """
    from ..replay.t4_dataset import _table, annotation_dir  # noqa: PLC0415
    from ..t4_settings import LIDAR_CHANNEL  # noqa: PLC0415

    if not dataset.is_dir():
        raise ValueError(
            f"{dataset}: no T4 dataset of the run, which its sensor data comes "
            "from (run it with t4.enabled=true)"
        )
    index = frame_index_path(dataset)
    if not index.is_file():
        raise ValueError(
            f"{index}: not here, so the frames of the data in {dataset} are "
            "unknown (a run before it was written has none)"
        )
    tables = annotation_dir(dataset)
    try:
        loaded = json.loads(index.read_text(encoding="utf-8"))
        if loaded["version"] != _INDEX_VERSION:
            raise ValueError(f"version {loaded['version']} is not {_INDEX_VERSION}")
        rear_axle = float(loaded["rear_axle_offset_m"])
        by_stamp = {int(row["timestamp_us"]): row for row in loaded["frames"]}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{index}: {type(error).__name__}: {error}") from error
    sweeps: dict[int, Path] = {}
    images: dict[str, dict[int, _Image]] = {}
    models: list[CameraModel] = []
    try:
        channels = {
            row["token"]: str(row["channel"]) for row in _table(tables, "sensor")
        }
        calibrated: dict[str, str] = {}
        for row in _table(tables, "calibrated_sensor"):
            channel = calibrated[row["token"]] = channels[row["sensor_token"]]
            if row.get("camera_intrinsic"):
                models.append(
                    CameraModel(
                        name=channel,
                        rotation=_rotation(row["rotation"]),
                        translation=np.array(row["translation"], dtype=np.float64),
                        intrinsics=np.array(row["camera_intrinsic"], dtype=np.float64),
                        distortion=np.array(
                            row.get("camera_distortion") or [], dtype=np.float64
                        ),
                    )
                )
                images[channel] = {}
        for row in _table(tables, "sample_data"):
            channel = calibrated[row["calibrated_sensor_token"]]
            key_frame = by_stamp[int(row["timestamp"])]
            path = tables.parent / row["filename"]
            if channel == LIDAR_CHANNEL:
                sweeps[int(key_frame["frame"])] = path
            elif channel in images:
                images[channel][int(key_frame["cameras"][channel])] = _Image(
                    path, int(row["width"]), int(row["height"])
                )
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{tables}: not the dataset {index} is of ({type(error).__name__}: {error})"
        ) from error
    if lidar and LIDAR_CHANNEL not in channels.values():
        raise ValueError(f"{dataset}: the run had no LiDAR (driver.lidars)")
    if cameras and not models:
        raise ValueError(f"{dataset}: the run had no camera (driver.cameras)")
    return RunSensors(
        rear_axle_offset_m=rear_axle,
        sweeps=sweeps if lidar else None,
        cameras=models if cameras else None,
        images=images if cameras else {},
    )


def _rotation(wxyz: Sequence[float]) -> npt.NDArray[np.float64]:
    from carla_driver_interface.geometry import Pose  # noqa: PLC0415

    w, x, y, z = (float(v) for v in wxyz)
    pose = Pose(position=np.zeros(3), quat_xyzw=np.array([x, y, z, w]))
    return np.asarray(pose.rotation_matrix, dtype=np.float64)


def _read_sweep(path: Path) -> npt.NDArray[np.float32]:
    values = np.fromfile(path, dtype="<f4")
    if values.size % _SWEEP_COLUMNS:
        raise ValueError(f"{path}: not a sweep of {_SWEEP_COLUMNS} float32 columns")
    return values.reshape(-1, _SWEEP_COLUMNS)


def _read_image(image: _Image) -> npt.NDArray[np.uint8]:
    """The image's RGB pixels."""
    import io  # noqa: PLC0415

    from PIL import Image, ImageOps  # noqa: PLC0415

    encoded = image.path.read_bytes()
    try:
        if not encoded:
            raise ValueError("empty")
        with Image.open(io.BytesIO(encoded)) as opened:
            # Turned as its EXIF orientation says, as OpenCV's decoder did.
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{image.path}: not an image") from exc
    if rgb.shape[:2] != (image.height, image.width):
        # Its camera's intrinsics are of the size the dataset says.
        raise ValueError(
            f"{image.path}: {rgb.shape[1]}x{rgb.shape[0]}, but the dataset says "
            f"{image.width}x{image.height}"
        )
    return np.asarray(rgb, dtype=np.uint8)


# -- writing it into a scene ----------------------------------------------------


def _taken_by_row(
    frames: Sequence[int], rows: Sequence[int], span: int, taken: Mapping[int, Any]
) -> dict[int, int]:
    """For each of *rows* (ascending indices into *frames*), the newest frame
    of *taken* since the row before it in *rows*, the row's own included; a
    row with none is left out.  Never one after the row: a scene's row shows
    what had been observed by then.

    The first of *rows* looks back *span* ticks, the time between two of them,
    as every other one does: one sensor step, whether or not it starts before
    the scene does (as a scene's first row looks back one step before it)."""
    found: dict[int, int] = {}
    previous: Optional[int] = None
    for row in rows:
        since = frames[row] - span if previous is None else frames[previous]
        previous = row
        for frame in range(frames[row], since, -1):
            if frame in taken:
                found[row] = frame
                break
    return found


def fill_sensors(
    scene: pb.T4Scene,
    sensors: RunSensors,
    frames: Sequence[int],
    step: int,
    *,
    tick_ns: int = _TICK_NS,
    every_rows: int = 1,
    max_bytes: int = MAX_SENSOR_BYTES,
) -> None:
    """Put the run's sweeps and images on the rows of *scene*.

    A row with sensor data gets the newest of each sensor's data taken since
    the row with sensor data before it (one sensor step back for the first),
    stamped with the time it was taken: a sensor's key frames need not be on
    the scene's grid.  A row none came on has none.

    Args:
        scene: The scene of the rows on the CARLA *frames*.
        sensors: The run's sensor data.
        frames: The rows' CARLA frames, *step* ticks apart.
        step: The ticks between two rows.
        tick_ns: The time one tick covers.
        every_rows: Only every this many rows, counted from the scene's
            current one, carries sensor data: the newest taken in the
            *every_rows* rows up to it.
        max_bytes: The most sensor data to write.

    Raises:
        SensorDataTooLargeError: If there is more than *max_bytes*; the scene
            is left as it was.
        ValueError: If a file is not what the dataset says.
    """
    count = len(frames)
    rows = range(scene.current_index % every_rows, count, every_rows)
    span = step * every_rows
    sweeps = (
        {}
        if sensors.sweeps is None
        else _taken_by_row(frames, rows, span, sensors.sweeps)
    )
    images = {
        name: _taken_by_row(frames, rows, span, taken)
        for name, taken in sensors.images.items()
    }
    size = sum(
        sensors.sweeps[frame].stat().st_size
        for frame in sweeps.values()
        if sensors.sweeps is not None
    )
    for name, by_row in images.items():
        for frame in by_row.values():
            image = sensors.images[name][frame]
            size += 3 * image.width * image.height
    if size > max_bytes:
        raise SensorDataTooLargeError(
            f"the scene's sensor data is {size / 1e9:.1f} GB (images are stored "
            f"uncompressed), and one scene holds at most {max_bytes / 1e9:.1f} GB: "
            f"put it on fewer rows, at least {math.ceil(size / max_bytes)} times "
            "further apart (t4scene.sensor_step_s, --sensor-step), or leave the "
            "cameras out"
        )

    # On the scene's own clock, which is the driver policy's session clock when
    # the log has its decisions (t4_scene.decisions), not the log's.
    start_ns = int(array_from_proto(scene.timestamps_ns)[0])

    def time_ns(frame: int) -> int:
        return start_ns + (frame - frames[0]) * tick_ns

    if sensors.sweeps is not None:
        for row in range(count):
            message = scene.lidar.rows.add()
            if row in sweeps:
                points = _read_sweep(sensors.sweeps[sweeps[row]])
                message.value.lidar_pc.CopyFrom(numeric_array(points, "f4"))
                message.value.timestamp_ns = time_ns(sweeps[row])
    if sensors.cameras is not None:
        for row in range(count):
            register = scene.cameras.rows.add()
            if not any(row in by_row for by_row in images.values()):
                continue
            # Every camera, in one order on every row: one without an image on
            # this row is there with its calibration alone.
            for model in sensors.cameras:
                taken_on = images[model.name].get(row)
                register.value.cameras.append(
                    camera_message(model)
                    if taken_on is None
                    else camera_message(
                        model,
                        _read_image(sensors.images[model.name][taken_on]),
                        time_ns(taken_on),
                    )
                )
