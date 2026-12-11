"""The T4 dataset's ROS 2 bag, in MCAP (``t4.mcap``; the ``t4`` extra).

With ``t4.mcap=true`` a run's T4 dataset (:mod:`autoware_carla_scenario.t4`)
also holds its key frames as a ROS 2 bag, where a T4 dataset keeps the bag
it was made from: ``{stem}.t4/0/input_bag/``, one MCAP file
(``{stem}_0.mcap``, the ``ros2`` profile, CDR messages) and rosbag2's
``metadata.yaml``, so ``ros2 bag play``/``ros2 bag info`` (Humble or later,
with ``rosbag2_storage_mcap``), Foxglove and the ``mcap`` tools all read it.

It holds what the dataset's samples do, on the same key frames and with the
same timestamps, as the topics Autoware's own logs use (docs/t4_dataset.md,
"MCAP"):

* ``/tf_static``: ``base_link`` to each camera's optical frame (latched);
* ``/tf`` and ``/localization/kinematic_state``: the ego's ``base_link`` in
  the ``map`` frame, and its twist in its own frame;
* ``/sensing/lidar/concatenated/pointcloud``: the key frame's sweeps as one
  ``PointCloud2`` in ``base_link`` (``x, y, z, intensity``, float32,
  intensity on the 0-255 scale), ``LIDAR_CONCAT``'s points;
* ``/sensing/camera/<logical id>/image_raw/compressed`` and ``.../camera_info``:
  each camera's JPEG frame and its calibration (the dataset's intrinsics and
  distortion);
* ``/perception/object_recognition/ground_truth/markers``: the annotated
  boxes, as ``visualization_msgs/MarkerArray`` cubes in the ``map`` frame.

The run's thread only hands each key frame over: a thread of the bag's own
encodes the recorder's raw camera frames, serialises the messages and writes
them, as the dataset's writer does its files.  Like the dataset, the bag is
best effort: a failure is logged, the bag is removed and the run goes on.
"""

from __future__ import annotations

import importlib
import logging
import queue
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
import yaml

from ._ros2_msgdefs import MSGDEFS

__all__ = [
    "BAG_DIRECTORY",
    "BagBox",
    "BagCamera",
    "BagFrame",
    "BagUnavailableError",
    "CAMERA_INFO_TOPIC",
    "CAMERA_TOPIC",
    "INSTALL_HINT",
    "KINEMATIC_STATE_TOPIC",
    "LIDAR_TOPIC",
    "MARKERS_TOPIC",
    "McapBagWriter",
    "TF_STATIC_TOPIC",
    "TF_TOPIC",
    "camera_frame_id",
    "camera_info",
    "markers",
    "point_cloud",
    "require_bag_writer",
]

logger = logging.getLogger(__name__)

#: How to install what this module needs: the ``t4`` extra, as for the dataset.
INSTALL_HINT = "pip install 'autoware-carla-scenario[t4]'"
#: Where a T4 dataset keeps its ROS bag, under its version directory.
BAG_DIRECTORY = "input_bag"
#: rosbag2's metadata version written: Humble's, which every later rosbag2
#: reads too.
_METADATA_VERSION = 5

TF_TOPIC = "/tf"
TF_STATIC_TOPIC = "/tf_static"
KINEMATIC_STATE_TOPIC = "/localization/kinematic_state"
LIDAR_TOPIC = "/sensing/lidar/concatenated/pointcloud"
#: A camera's topics, by its logical id.
CAMERA_TOPIC = "/sensing/camera/{logical_id}/image_raw/compressed"
CAMERA_INFO_TOPIC = "/sensing/camera/{logical_id}/camera_info"
MARKERS_TOPIC = "/perception/object_recognition/ground_truth/markers"

MAP_FRAME = "map"
BASE_LINK = "base_link"

#: How many key frames may wait for the bag's thread before the run's waits.
_QUEUE = 16
#: ``sensor_msgs/PointField``'s FLOAT32.
_FLOAT32 = 7
#: A marker's colour (RGBA) by T4 category; any other is grey.
_COLOURS = {
    "car": (0.2, 0.6, 1.0, 0.5),
    "truck": (0.1, 0.3, 0.9, 0.5),
    "bus": (0.5, 0.2, 0.9, 0.5),
    "motorcycle": (1.0, 0.6, 0.1, 0.5),
    "bicycle": (1.0, 0.9, 0.1, 0.5),
    "pedestrian": (1.0, 0.2, 0.2, 0.5),
}
_GREY = (0.7, 0.7, 0.7, 0.5)

#: rosbag2's QoS profiles (its ``offered_qos_profiles``, as Humble writes it):
#: reliable and volatile, kept-last; ``/tf_static`` transient local, so a
#: player latches it as tf2 expects.
_QOS = (
    "- history: 3\n"
    "  depth: 0\n"
    "  reliability: 1\n"
    "  durability: {durability}\n"
    "  deadline:\n"
    "    sec: 9223372036\n"
    "    nsec: 854775807\n"
    "  lifespan:\n"
    "    sec: 9223372036\n"
    "    nsec: 854775807\n"
    "  liveliness: 1\n"
    "  liveliness_lease_duration:\n"
    "    sec: 9223372036\n"
    "    nsec: 854775807\n"
    "  avoid_ros_namespace_conventions: false"
)
_VOLATILE = _QOS.format(durability=2)
_TRANSIENT_LOCAL = _QOS.format(durability=1)


class BagUnavailableError(RuntimeError):
    """``t4.mcap`` is set, but the MCAP packages are not installed."""


def require_bag_writer() -> tuple[ModuleType, ModuleType]:
    """The MCAP writer and mcap-ros2-support's CDR encoders, or raise
    :class:`BagUnavailableError` saying how to install them; called before a
    run starts, as the dataset's writer is."""
    try:
        return (
            importlib.import_module("mcap.writer"),
            importlib.import_module("mcap_ros2._dynamic"),
        )
    except ImportError as exc:
        raise BagUnavailableError(
            "t4.mcap is set, but mcap and mcap-ros2-support, which write the "
            f"T4 dataset's MCAP bag, are not installed: {INSTALL_HINT} "
            "(or set t4.mcap=false)"
        ) from exc


def camera_frame_id(logical_id: str) -> str:
    """The TF frame of camera *logical_id*'s optical frame (x right, y down,
    z forward), Autoware's naming."""
    return f"{logical_id}/camera_optical_link"


@dataclass(frozen=True)
class BagCamera:
    """A camera of the bag: its optical frame on ``base_link`` and its
    calibration, as the dataset's ``calibrated_sensor`` holds them."""

    logical_id: str
    #: The optical frame's position in ``base_link``.
    translation: tuple[float, float, float]
    #: Its rotation in ``base_link``, ``(w, x, y, z)``.
    rotation_wxyz: tuple[float, float, float, float]
    width: int
    height: int
    #: The 3x3 camera matrix.
    intrinsic: Sequence[Sequence[float]]
    #: OpenCV's coefficients: 5 (``plumb_bob``) or 8 (``rational_polynomial``).
    distortion: Sequence[float]


@dataclass(frozen=True)
class BagBox:
    """An annotated road user's box, in the ``map`` frame."""

    actor_id: int
    category: str
    center: tuple[float, float, float]
    #: ``(x, y, z, w)``.
    quat_xyzw: tuple[float, float, float, float]
    #: ``(length, width, height)``.
    size: tuple[float, float, float]


@dataclass
class BagFrame:
    """One key frame, as the run's thread hands it over."""

    timestamp_ns: int
    #: ``base_link`` in the ``map`` frame.
    position: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    #: The twist of ``base_link`` in its own frame.
    linear: tuple[float, float, float]
    angular: tuple[float, float, float]
    #: The sweeps, ``[N, 4]`` float32 in ``base_link``, intensity 0-255.
    clouds: list[npt.NDArray[np.float32]] = field(default_factory=list)
    #: ``(logical id, JPEG)``.
    jpegs: list[tuple[str, bytes]] = field(default_factory=list)
    #: ``(logical id, BGRA pixels)``: the recorder's own cameras' frames.
    raw_frames: list[tuple[str, npt.NDArray[np.uint8]]] = field(default_factory=list)
    boxes: list[BagBox] = field(default_factory=list)


def _time(ns: int) -> dict[str, int]:
    return {"sec": ns // 1_000_000_000, "nanosec": ns % 1_000_000_000}


def _header(ns: int, frame_id: str) -> dict[str, Any]:
    return {"stamp": _time(ns), "frame_id": frame_id}


def _xyz(v: Sequence[float]) -> dict[str, float]:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _quat(q: Sequence[float]) -> dict[str, float]:
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}


def point_cloud(ns: int, clouds: Sequence[npt.NDArray[np.float32]]) -> dict[str, Any]:
    """The ``sensor_msgs/PointCloud2`` of *clouds*, concatenated, in
    ``base_link``."""
    points = (
        np.concatenate([np.asarray(c, np.float32).reshape(-1, 4) for c in clouds])
        if clouds
        else np.zeros((0, 4), np.float32)
    )
    points = np.ascontiguousarray(points, dtype="<f4")
    count = int(points.shape[0])
    return {
        "header": _header(ns, BASE_LINK),
        "height": 1,
        "width": count,
        "fields": [
            {"name": name, "offset": 4 * i, "datatype": _FLOAT32, "count": 1}
            for i, name in enumerate(("x", "y", "z", "intensity"))
        ],
        "is_bigendian": False,
        "point_step": 16,
        "row_step": 16 * count,
        "data": points.tobytes(),
        "is_dense": bool(np.isfinite(points).all()),
    }


def camera_info(ns: int, camera: BagCamera) -> dict[str, Any]:
    """The ``sensor_msgs/CameraInfo`` of *camera*: its matrix, distortion and
    the projection of an unrectified camera."""
    k = [float(v) for row in camera.intrinsic for v in row]
    distortion = [float(v) for v in camera.distortion]
    return {
        "header": _header(ns, camera_frame_id(camera.logical_id)),
        "height": int(camera.height),
        "width": int(camera.width),
        "distortion_model": (
            "rational_polynomial" if len(distortion) == 8 else "plumb_bob"
        ),
        "d": distortion,
        "k": k,
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [k[0], k[1], k[2], 0.0, k[3], k[4], k[5], 0.0, k[6], k[7], k[8], 0.0],
        "binning_x": 0,
        "binning_y": 0,
        "roi": {},
    }


def markers(ns: int, boxes: Sequence[BagBox]) -> dict[str, Any]:
    """The boxes as a ``visualization_msgs/MarkerArray``: a ``DELETEALL``,
    then one cube a box, its namespace the category and its id the actor's."""
    items: list[dict[str, Any]] = [
        {"header": _header(ns, MAP_FRAME), "action": 3}  # DELETEALL
    ]
    for box in boxes:
        r, g, b, a = _COLOURS.get(box.category, _GREY)
        items.append(
            {
                "header": _header(ns, MAP_FRAME),
                "ns": box.category,
                # int32: CARLA's actor ids are far below 2**31.
                "id": int(box.actor_id) & 0x7FFFFFFF,
                "type": 1,  # CUBE
                "action": 0,  # ADD
                "pose": {
                    "position": _xyz(box.center),
                    "orientation": _quat(box.quat_xyzw),
                },
                "scale": _xyz(box.size),
                "color": {"r": r, "g": g, "b": b, "a": a},
                "text": f"{box.category}#{box.actor_id}",
            }
        )
    return {"markers": items}


class McapBagWriter:
    """Writes one run's bag, ``<data_root>/input_bag/``, on a thread of its own.

    Args:
        data_root: The dataset's version directory (``{stem}.t4/0``).
        stem: The run's file stem; the bag file is ``{stem}_0.mcap``.
        cameras: The cameras, in the order the dataset declares them.
        jpeg_quality: The quality the recorder's own frames are encoded at.
        modules: The MCAP writer and CDR encoders
            (:func:`require_bag_writer`), imported when None.
    """

    def __init__(
        self,
        data_root: Path,
        stem: str,
        cameras: Sequence[BagCamera],
        *,
        lidar: bool,
        jpeg_quality: int = 90,
        modules: Optional[tuple[ModuleType, ModuleType]] = None,
    ) -> None:
        mcap_writer, dynamic = modules if modules is not None else require_bag_writer()
        self.directory = Path(data_root) / BAG_DIRECTORY
        self.file_name = f"{stem}_0.mcap"
        self._cameras = list(cameras)
        self._jpeg_quality = int(jpeg_quality)
        self._existed = self.directory.exists()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._stream = open(self.directory / self.file_name, "wb")  # noqa: SIM115
        try:
            self._writer = mcap_writer.Writer(
                self._stream, compression=mcap_writer.CompressionType.ZSTD
            )
            self._writer.start(profile="ros2", library="autoware_carla_scenario")
            self._encoders: dict[str, Callable[[Any], bytes]] = {}
            self._schemas: dict[str, int] = {}
            for name, text in MSGDEFS.items():
                self._schemas[name] = self._writer.register_schema(
                    name=name, encoding="ros2msg", data=text.encode()
                )
                self._encoders[name] = dynamic.serialize_dynamic(name, text)[name]
            #: Each topic's channel id, type and message count.
            self._topics: dict[str, tuple[int, str, int]] = {}
            self._channel(TF_STATIC_TOPIC, "tf2_msgs/msg/TFMessage", _TRANSIENT_LOCAL)
            self._channel(TF_TOPIC, "tf2_msgs/msg/TFMessage")
            self._channel(KINEMATIC_STATE_TOPIC, "nav_msgs/msg/Odometry")
            if lidar:
                self._channel(LIDAR_TOPIC, "sensor_msgs/msg/PointCloud2")
            for camera in self._cameras:
                self._channel(
                    CAMERA_TOPIC.format(logical_id=camera.logical_id),
                    "sensor_msgs/msg/CompressedImage",
                )
                self._channel(
                    CAMERA_INFO_TOPIC.format(logical_id=camera.logical_id),
                    "sensor_msgs/msg/CameraInfo",
                )
            self._channel(MARKERS_TOPIC, "visualization_msgs/msg/MarkerArray")
        except BaseException:
            self._stream.close()
            self._remove()
            raise
        self._first_ns: Optional[int] = None
        self._last_ns = 0
        self._failed = False
        self._queue: queue.Queue[Optional[BagFrame]] = queue.Queue(maxsize=_QUEUE)
        self._thread = threading.Thread(
            target=self._run, name="t4-mcap-bag", daemon=True
        )
        self._thread.start()

    @property
    def path(self) -> Path:
        """The MCAP file."""
        return self.directory / self.file_name

    @property
    def failed(self) -> bool:
        """Whether writing failed: the bag is then removed as it closes."""
        return self._failed

    def fail(self) -> None:
        """Stop the bag: nothing more is written, and it is removed as it
        closes (a key frame the run's thread could not hand over)."""
        self._failed = True

    def _channel(self, topic: str, type_name: str, qos: str = _VOLATILE) -> None:
        channel_id = self._writer.register_channel(
            topic=topic,
            message_encoding="cdr",
            schema_id=self._schemas[type_name],
            metadata={"offered_qos_profiles": qos},
        )
        self._topics[topic] = (channel_id, type_name, 0)

    # -- The run's thread -------------------------------------------------

    def write(self, frame: BagFrame) -> None:
        """Hand key frame *frame* to the bag's thread; waits only when it is
        :data:`_QUEUE` frames behind.  Nothing once writing has failed."""
        if not self._failed:
            self._queue.put(frame)

    def close(self) -> Optional[Path]:
        """Write what is queued, finish the file and its ``metadata.yaml``;
        the bag's directory, or ``None`` when it failed or holds nothing
        (logged, and removed)."""
        self._queue.put(None)
        self._thread.join()
        try:
            if not self._failed:
                self._writer.finish()
        except Exception:  # noqa: BLE001 - best effort, like the dataset
            logger.exception("T4 MCAP bag: could not finish %s", self.path)
            self._failed = True
        finally:
            self._stream.close()
        if self._failed or self._first_ns is None:
            if not self._failed:
                logger.warning("T4 MCAP bag: no key frame; %s not written", self.path)
            self._remove()
            return None
        try:
            self._write_metadata()
        except Exception:  # noqa: BLE001 - best effort, like the dataset
            logger.exception("T4 MCAP bag: could not write %s's metadata", self.path)
            self._remove()
            return None
        return self.directory

    def _remove(self) -> None:
        if self._existed:
            (self.directory / self.file_name).unlink(missing_ok=True)
        else:
            shutil.rmtree(self.directory, ignore_errors=True)

    # -- The bag's thread -------------------------------------------------

    def _run(self) -> None:
        while True:
            frame = self._queue.get()
            if frame is None:
                return
            if self._failed:
                continue
            try:
                self._write_frame(frame)
            except Exception:  # noqa: BLE001 - the bag stops, the run goes on
                logger.exception("T4 MCAP bag: writing stopped (%s)", self.path)
                self._failed = True

    def _message(self, topic: str, ns: int, message: Any) -> None:
        channel_id, type_name, count = self._topics[topic]
        self._writer.add_message(
            channel_id=channel_id,
            log_time=ns,
            publish_time=ns,
            sequence=count,
            data=self._encoders[type_name](message),
        )
        self._topics[topic] = (channel_id, type_name, count + 1)

    def _write_frame(self, frame: BagFrame) -> None:
        ns = int(frame.timestamp_ns)
        if self._first_ns is None:
            self._first_ns = ns
            self._message(
                TF_STATIC_TOPIC,
                ns,
                {
                    "transforms": [
                        {
                            "header": _header(ns, BASE_LINK),
                            "child_frame_id": camera_frame_id(c.logical_id),
                            "transform": {
                                "translation": _xyz(c.translation),
                                "rotation": _quat(
                                    (*c.rotation_wxyz[1:], c.rotation_wxyz[0])
                                ),
                            },
                        }
                        for c in self._cameras
                    ]
                },
            )
        self._last_ns = max(self._last_ns, ns)
        pose = {"position": _xyz(frame.position), "orientation": _quat(frame.quat_xyzw)}
        self._message(
            TF_TOPIC,
            ns,
            {
                "transforms": [
                    {
                        "header": _header(ns, MAP_FRAME),
                        "child_frame_id": BASE_LINK,
                        "transform": {
                            "translation": _xyz(frame.position),
                            "rotation": _quat(frame.quat_xyzw),
                        },
                    }
                ]
            },
        )
        self._message(
            KINEMATIC_STATE_TOPIC,
            ns,
            {
                "header": _header(ns, MAP_FRAME),
                "child_frame_id": BASE_LINK,
                "pose": {"pose": pose, "covariance": [0.0] * 36},
                "twist": {
                    "twist": {
                        "linear": _xyz(frame.linear),
                        "angular": _xyz(frame.angular),
                    },
                    "covariance": [0.0] * 36,
                },
            },
        )
        if frame.clouds and LIDAR_TOPIC in self._topics:
            self._message(LIDAR_TOPIC, ns, point_cloud(ns, frame.clouds))
        images = list(frame.jpegs)
        for logical_id, pixels in frame.raw_frames:
            images.append((logical_id, self._encode(pixels)))
        cameras = {c.logical_id: c for c in self._cameras}
        for logical_id, jpeg in images:
            camera = cameras.get(logical_id)
            if camera is None:
                continue
            self._message(
                CAMERA_TOPIC.format(logical_id=logical_id),
                ns,
                {
                    "header": _header(ns, camera_frame_id(logical_id)),
                    "format": "jpeg",
                    "data": bytes(jpeg),
                },
            )
            self._message(
                CAMERA_INFO_TOPIC.format(logical_id=logical_id),
                ns,
                camera_info(ns, camera),
            )
        self._message(MARKERS_TOPIC, ns, markers(ns, frame.boxes))

    def _encode(self, pixels: npt.NDArray[np.uint8]) -> bytes:
        """A BGRA frame as a JPEG, at the dataset's quality."""
        import cv2  # noqa: PLC0415

        ok, buffer = cv2.imencode(
            ".jpg",
            np.ascontiguousarray(pixels[:, :, :3]),
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok:
            raise ValueError("a camera frame could not be encoded as a JPEG")
        return bytes(buffer.tobytes())

    def _write_metadata(self) -> None:
        """rosbag2's ``metadata.yaml`` of the one file, as Humble writes it."""
        first = int(self._first_ns or 0)
        duration = max(0, self._last_ns - first)
        topics = [
            (topic, type_name, count)
            for topic, (_, type_name, count) in self._topics.items()
            if count > 0
        ]
        total = sum(count for _, _, count in topics)
        info = {
            "rosbag2_bagfile_information": {
                "version": _METADATA_VERSION,
                "storage_identifier": "mcap",
                "duration": {"nanoseconds": duration},
                "starting_time": {"nanoseconds_since_epoch": first},
                "message_count": total,
                "topics_with_message_count": [
                    {
                        "topic_metadata": {
                            "name": topic,
                            "type": type_name,
                            "serialization_format": "cdr",
                            "offered_qos_profiles": (
                                _TRANSIENT_LOCAL
                                if topic == TF_STATIC_TOPIC
                                else _VOLATILE
                            ),
                        },
                        "message_count": count,
                    }
                    for topic, type_name, count in topics
                ],
                "compression_format": "",
                "compression_mode": "",
                "relative_file_paths": [self.file_name],
                "files": [
                    {
                        "path": self.file_name,
                        "starting_time": {"nanoseconds_since_epoch": first},
                        "duration": {"nanoseconds": duration},
                        "message_count": total,
                    }
                ],
            }
        }
        (self.directory / "metadata.yaml").write_text(
            yaml.safe_dump(info, sort_keys=False)
        )
