"""A T4 dataset as a ROS 2 bag in MCAP (``t4.mcap``; the ``t4`` extra).

With ``t4.mcap=true`` a run's T4 dataset (:mod:`autoware_carla_scenario.t4`)
also holds its key frames as a ROS 2 bag, where a T4 dataset keeps the bag it
was made from: ``{stem}.t4/0/input_bag/``, one MCAP file (``{stem}_0.mcap``,
the ``ros2`` profile, CDR messages) and rosbag2's ``metadata.yaml``, so
``ros2 bag play``/``ros2 bag info`` (Humble or later, with
``rosbag2_storage_mcap``), Foxglove and the ``mcap`` tools all read it.

The bag is written from the finished dataset -- its tables and its files --
once the run's dataset is complete (:func:`write_bag`), so it holds exactly
what the dataset does, on the samples' timestamps, as the topics Autoware's
own logs use (docs/t4_dataset.md, "MCAP"):

* ``/tf_static``: ``base_link`` to each camera's optical frame (latched);
* ``/tf`` and ``/localization/kinematic_state``: ``ego_pose``, the ego's
  ``base_link`` in the ``map`` frame, and its twist in its own frame;
* ``/sensing/lidar/concatenated/pointcloud``: ``LIDAR_CONCAT``'s sweep, its
  file's bytes as a ``PointCloud2`` in ``base_link``;
* ``/sensing/camera/<channel, lower-cased>/image_raw/compressed`` and
  ``.../camera_info``: each camera's JPEG file and its calibration;
* ``/perception/object_recognition/ground_truth/objects``: the sample's
  annotations as Autoware's ``autoware_perception_msgs/TrackedObjects`` in
  ``map``.

Nothing of it runs while the scenario does.  Like the dataset, the bag is best
effort: a failure is logged, and leaves the dataset and an earlier bag as they
were (#3927).
"""

from __future__ import annotations

import importlib
import json
import logging
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
import yaml

from ._ros2_msgdefs import MSGDEFS
from .atomic_file import _replace, _scratch

__all__ = [
    "BAG_DIRECTORY",
    "BagUnavailableError",
    "CAMERA_INFO_TOPIC",
    "CAMERA_TOPIC",
    "INSTALL_HINT",
    "KINEMATIC_STATE_TOPIC",
    "LIDAR_TOPIC",
    "OBJECTS_TOPIC",
    "TF_STATIC_TOPIC",
    "TF_TOPIC",
    "camera_frame_id",
    "require_bag_writer",
    "write_bag",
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
#: A camera's topics, by its channel lower-cased (its driver logical id).
CAMERA_TOPIC = "/sensing/camera/{name}/image_raw/compressed"
CAMERA_INFO_TOPIC = "/sensing/camera/{name}/camera_info"
OBJECTS_TOPIC = "/perception/object_recognition/ground_truth/objects"

MAP_FRAME = "map"
BASE_LINK = "base_link"
#: The channel of the dataset's concatenated sweep (``t4_settings.LIDAR_CHANNEL``).
_LIDAR_CHANNEL = "LIDAR_CONCAT"
#: A T4 sweep's point: ``float32`` ``(x, y, z, intensity, ring)``.
_POINT_STEP = 20
#: ``sensor_msgs/PointField``'s FLOAT32.
_FLOAT32 = 7
#: ``autoware_perception_msgs/ObjectClassification``'s label of each T4
#: category; any other is read by its words (:func:`_label`), else UNKNOWN (0).
_LABELS = {
    "car": 1,
    "truck": 2,
    "bus": 3,
    "trailer": 4,
    "motorcycle": 5,
    "bicycle": 6,
    "pedestrian": 7,
    "animal": 8,
}
#: The words that give a recorded dataset's category its own label before the
#: replay's kind would (``vehicle.trailer`` is a trailer, not a truck) (#3928).
_LABEL_WORDS = ("trailer", "animal")
#: ``TrackedObjectKinematics.AVAILABLE``: the boxes face the way they are going.
_ORIENTATION_AVAILABLE = 2
#: ``Shape.BOUNDING_BOX``.
_BOUNDING_BOX = 0
_NO_COVARIANCE = [0.0] * 36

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
    run starts, as the dataset's writer is.

    The encoders are ``mcap_ros2._dynamic``'s: its ``Writer`` registers no
    channel metadata, where rosbag2 keeps each topic's QoS.
    """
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


def camera_frame_id(name: str) -> str:
    """The TF frame of camera *name*'s optical frame (x right, y down, z
    forward), Autoware's naming."""
    return f"{name}/camera_optical_link"


def _time(ns: int) -> dict[str, int]:
    return {"sec": ns // 1_000_000_000, "nanosec": ns % 1_000_000_000}


def _header(ns: int, frame_id: str) -> dict[str, Any]:
    return {"stamp": _time(ns), "frame_id": frame_id}


def _xyz(v: Sequence[float] | npt.NDArray[np.float64]) -> dict[str, float]:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _quat(wxyz: Sequence[float]) -> dict[str, float]:
    """A T4 rotation ``(w, x, y, z)`` as a ``geometry_msgs/Quaternion``."""
    w, x, y, z = (float(v) for v in wxyz)
    return {"x": x, "y": y, "z": z, "w": w}


def _rotation(wxyz: Sequence[float]) -> npt.NDArray[np.float64]:
    """The 3x3 rotation of a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(v) for v in wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _table(root: Path, name: str) -> list[dict[str, Any]]:
    path = root / "annotation" / f"{name}.json"
    rows: list[dict[str, Any]] = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    )
    return rows


class _Bag:
    """One MCAP file being written: its channels, made as their topics first
    appear, and how many messages each has had."""

    def __init__(
        self, stream: Any, mcap_writer: ModuleType, dynamic: ModuleType
    ) -> None:
        self.writer = mcap_writer.Writer(
            stream, compression=mcap_writer.CompressionType.ZSTD
        )
        self.writer.start(profile="ros2", library="autoware_carla_scenario")
        self._dynamic = dynamic
        self._schemas: dict[str, int] = {}
        self._encoders: dict[str, Callable[[Any], bytes]] = {}
        #: Each topic's channel id, type and QoS.
        self.topics: dict[str, tuple[int, str, str]] = {}
        self.counts: Counter[str] = Counter()
        self.first_ns: Optional[int] = None
        self.last_ns = 0

    def write(self, topic: str, type_name: str, ns: int, message: Any) -> None:
        if topic not in self.topics:
            self._channel(topic, type_name)
        channel_id = self.topics[topic][0]
        self.writer.add_message(
            channel_id=channel_id,
            log_time=ns,
            publish_time=ns,
            sequence=self.counts[topic],
            data=self._encoders[type_name](message),
        )
        self.counts[topic] += 1
        if self.first_ns is None:
            self.first_ns = ns
        self.last_ns = ns

    def _channel(self, topic: str, type_name: str) -> None:
        if type_name not in self._schemas:
            text = MSGDEFS[type_name]
            self._schemas[type_name] = self.writer.register_schema(
                name=type_name, encoding="ros2msg", data=text.encode()
            )
            self._encoders[type_name] = self._dynamic.serialize_dynamic(
                type_name, text
            )[type_name]
        qos = _TRANSIENT_LOCAL if topic == TF_STATIC_TOPIC else _VOLATILE
        channel_id = self.writer.register_channel(
            topic=topic,
            message_encoding="cdr",
            schema_id=self._schemas[type_name],
            metadata={"offered_qos_profiles": qos},
        )
        self.topics[topic] = (channel_id, type_name, qos)


def write_bag(
    data_root: Path,
    stem: str,
    modules: Optional[tuple[ModuleType, ModuleType]] = None,
) -> Optional[Path]:
    """Write the finished T4 dataset at *data_root* (its version directory,
    ``{stem}.t4/0``) as the ROS 2 bag ``input_bag/{stem}_0.mcap`` beside its
    ``metadata.yaml``; the bag's directory, or ``None`` when the dataset has
    no sample or the bag could not be written (logged).

    The bag and its ``metadata.yaml`` are written to scratch files beside
    them and renamed over them only once both are whole, so a write that
    fails -- the modules missing, a frame file unreadable -- leaves an
    earlier bag and its ``metadata.yaml`` as they were, and a first one
    leaves no ``input_bag/`` (#3927).  A dataset with no sample leaves them
    as they were too: there is nothing to replace them with, and a bag is
    never removed but by the one that replaces it.

    Args:
        data_root: The finished dataset's version directory.
        stem: The run's file stem, which names the bag's file.
        modules: The MCAP writer and CDR encoders (:func:`require_bag_writer`),
            imported when None.
    """
    directory = Path(data_root) / BAG_DIRECTORY
    path = directory / f"{stem}_0.mcap"
    metadata = directory / "metadata.yaml"
    try:
        # Before anything on disk is touched (#3927).
        mcap_writer, dynamic = modules if modules is not None else require_bag_writer()
    except Exception:  # noqa: BLE001 - best effort, like the dataset
        logger.exception("T4 MCAP bag: could not write %s", path)
        return None
    existed = directory.exists()
    scratches: list[str] = []
    written = False
    try:
        directory.mkdir(parents=True, exist_ok=True)
        scratches.append(_scratch(str(path)))
        with open(scratches[0], "wb") as stream:
            bag = _Bag(stream, mcap_writer, dynamic)
            _write_samples(bag, Path(data_root))
            bag.writer.finish()
        if bag.first_ns is None:
            logger.warning(
                "T4 MCAP bag: the dataset has no sample; %s not written", path
            )
        else:
            scratches.append(_scratch(str(metadata)))
            Path(scratches[1]).write_text(
                _metadata_text(bag, path.name), encoding="utf-8"
            )
            # Both whole: the bag first, then the metadata naming it.
            _replace(scratches[0], str(path))
            _replace(scratches[1], str(metadata))
            written = True
    except Exception:  # noqa: BLE001 - best effort, like the dataset
        logger.exception("T4 MCAP bag: could not write %s", path)
    finally:
        for name in scratches:  # gone once renamed
            Path(name).unlink(missing_ok=True)
        if not written and not existed:
            shutil.rmtree(directory, ignore_errors=True)
    return directory if written else None


def _write_samples(bag: _Bag, root: Path) -> None:
    """Every sample of the dataset at *root*, oldest first."""
    channels = {s["token"]: s["channel"] for s in _table(root, "sensor")}
    calibrations = {c["token"]: c for c in _table(root, "calibrated_sensor")}
    poses = {p["token"]: p for p in _table(root, "ego_pose")}
    categories = {c["token"]: c["name"] for c in _table(root, "category")}
    labels = {
        i["token"]: _label(categories.get(i["category_token"], ""))
        for i in _table(root, "instance")
    }
    data_by_sample: dict[str, list[dict[str, Any]]] = {}
    for item in _table(root, "sample_data"):
        # Key frames only: a recorded dataset's sweeps and camera frames
        # between them carry their sample's token too, and would land on its
        # topics at its stamp (#3928).  A row without ``is_key_frame`` is one;
        # the framework's own are all key frames.
        if item.get("is_key_frame") is False:
            continue
        data_by_sample.setdefault(item["sample_token"], []).append(item)
    boxes_by_sample: dict[str, list[dict[str, Any]]] = {}
    for box in _table(root, "sample_annotation"):
        boxes_by_sample.setdefault(box["sample_token"], []).append(box)
    lidars = {
        token
        for token, c in calibrations.items()
        if channels.get(c["sensor_token"]) == _LIDAR_CHANNEL
    }
    #: Each camera's name (its channel lower-cased) and ``CameraInfo`` but
    #: its header, by calibration token.
    cameras = {
        token: (channels[c["sensor_token"]].lower(), _camera_info(c))
        for token, c in calibrations.items()
        if c.get("camera_intrinsic") and c["sensor_token"] in channels
    }

    samples = sorted(_table(root, "sample"), key=lambda s: s["timestamp"])
    for index, sample in enumerate(samples):
        data = data_by_sample.get(sample["token"], [])
        if not data:
            continue
        ns = int(sample["timestamp"]) * 1000
        if bag.first_ns is None:
            bag.write(
                TF_STATIC_TOPIC,
                "tf2_msgs/msg/TFMessage",
                ns,
                {
                    "transforms": [
                        _transform(
                            ns, BASE_LINK, camera_frame_id(name), calibrations[t]
                        )
                        for t, (name, _) in cameras.items()
                    ]
                },
            )
        # A key frame's pose: *data* holds no other (#3928).
        _write_ego(bag, ns, poses[data[0]["ego_pose_token"]])
        for item in data:
            token = item["calibrated_sensor_token"]
            if token in cameras:
                name, info = cameras[token]
                header = _header(ns, camera_frame_id(name))
                jpeg = (root / item["filename"]).read_bytes()
                bag.write(
                    CAMERA_TOPIC.format(name=name),
                    "sensor_msgs/msg/CompressedImage",
                    ns,
                    {"header": header, "format": "jpeg", "data": jpeg},
                )
                bag.write(
                    CAMERA_INFO_TOPIC.format(name=name),
                    "sensor_msgs/msg/CameraInfo",
                    ns,
                    {
                        **info,
                        "header": header,
                        "width": int(item.get("width") or 0),
                        "height": int(item.get("height") or 0),
                    },
                )
            elif token in lidars:
                sweep = (root / item["filename"]).read_bytes()
                bag.write(
                    LIDAR_TOPIC,
                    "sensor_msgs/msg/PointCloud2",
                    ns,
                    _point_cloud(ns, sweep),
                )
        bag.write(
            OBJECTS_TOPIC,
            "autoware_perception_msgs/msg/TrackedObjects",
            ns,
            _tracked_objects(ns, boxes_by_sample.get(sample["token"], []), labels),
        )
        logger.debug("T4 MCAP bag: sample %d of %d written", index + 1, len(samples))


def _label(name: str) -> int:
    """The ``ObjectClassification`` label of the T4 category *name*: its own
    in :data:`_LABELS`; else, for a recorded dataset's dotted name
    (``vehicle.car``, ``pedestrian.adult``, ``vehicle.trailer``), the label of
    a word of :data:`_LABEL_WORDS` in it, else of the kind the replay reads it
    as (:func:`~.replay.t4_dataset.kind_of_category`); else UNKNOWN (0)
    (#3928)."""
    label = _LABELS.get(name)
    if label is not None:
        return label
    # Imported here: only a name the framework does not write needs it.
    from .replay.t4_dataset import category_words, kind_of_category  # noqa: PLC0415

    words = category_words(name)
    for word in _LABEL_WORDS:
        if word in words:
            return _LABELS[word]
    return _LABELS.get(kind_of_category(name) or "", 0)


def _transform(
    ns: int, parent: str, child: str, pose: dict[str, Any]
) -> dict[str, Any]:
    """A T4 pose (``translation``, ``rotation`` ``(w, x, y, z)``) as a
    ``geometry_msgs/TransformStamped`` from *parent* to *child*."""
    return {
        "header": _header(ns, parent),
        "child_frame_id": child,
        "transform": {
            "translation": _xyz(pose["translation"]),
            "rotation": _quat(pose["rotation"]),
        },
    }


def _write_ego(bag: _Bag, ns: int, pose: dict[str, Any]) -> None:
    """An ``ego_pose`` as ``/tf`` and ``/localization/kinematic_state``."""
    transform = _transform(ns, MAP_FRAME, BASE_LINK, pose)
    bag.write(TF_TOPIC, "tf2_msgs/msg/TFMessage", ns, {"transforms": [transform]})
    twist = pose.get("twist") or [0.0] * 6
    # T4's twist is (vx, vy, vz, yaw_rate, pitch_rate, roll_rate) (t4-devkit's
    # EgoPose); the Odometry's angular Vector3 is the rates about (x, y, z),
    # that is (roll_rate, pitch_rate, yaw_rate).
    yaw_rate, pitch_rate, roll_rate = twist[3:6]
    bag.write(
        KINEMATIC_STATE_TOPIC,
        "nav_msgs/msg/Odometry",
        ns,
        {
            "header": transform["header"],
            "child_frame_id": BASE_LINK,
            "pose": {
                "pose": {
                    "position": transform["transform"]["translation"],
                    "orientation": transform["transform"]["rotation"],
                },
                "covariance": _NO_COVARIANCE,
            },
            "twist": {
                "twist": {
                    "linear": _xyz(twist[:3]),
                    "angular": _xyz((roll_rate, pitch_rate, yaw_rate)),
                },
                "covariance": _NO_COVARIANCE,
            },
        },
    )


def _point_cloud(ns: int, sweep: bytes) -> dict[str, Any]:
    """A T4 sweep's file as a ``sensor_msgs/PointCloud2`` in ``base_link``:
    its bytes as they are, ``x, y, z, intensity`` named and the ring after
    them left as padding."""
    count = len(sweep) // _POINT_STEP
    return {
        "header": _header(ns, BASE_LINK),
        "height": 1,
        "width": count,
        "fields": [
            {"name": name, "offset": 4 * i, "datatype": _FLOAT32, "count": 1}
            for i, name in enumerate(("x", "y", "z", "intensity"))
        ],
        "is_bigendian": False,
        "point_step": _POINT_STEP,
        "row_step": _POINT_STEP * count,
        "data": sweep[: _POINT_STEP * count],
        "is_dense": True,
    }


def _camera_info(calibration: dict[str, Any]) -> dict[str, Any]:
    """A camera's ``sensor_msgs/CameraInfo`` but its header and size: its
    matrix, distortion and the projection of an unrectified camera."""
    k = [float(v) for row in calibration["camera_intrinsic"] for v in row]
    distortion = [float(v) for v in calibration.get("camera_distortion") or []]
    return {
        "distortion_model": (
            "rational_polynomial" if len(distortion) == 8 else "plumb_bob"
        ),
        "d": distortion,
        "k": k,
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [k[0], k[1], k[2], 0.0, k[3], k[4], k[5], 0.0, k[6], k[7], k[8], 0.0],
    }


def _object_uuid(instance_token: str) -> bytes:
    """A T4 instance's ``unique_identifier_msgs/UUID``: the first 16 bytes of
    its (hex) token, so one instance is one object over the whole run."""
    try:
        raw = bytes.fromhex(instance_token)
    except ValueError:
        raw = instance_token.encode()
    return raw[:16].ljust(16, b"\0")


def _tracked_objects(
    ns: int, boxes: Sequence[dict[str, Any]], labels: dict[str, int]
) -> dict[str, Any]:
    """A sample's annotations as ``autoware_perception_msgs/TrackedObjects``
    in ``map``: ground truth, so certain (probability 1, no covariance) and
    facing the known way; each twist in the object's own frame, as
    Autoware's are (T4 keeps a box's velocity in the map frame)."""
    objects = []
    for box in boxes:
        width, length, height = box["size"]
        velocity = [0.0 if v is None else float(v) for v in box.get("velocity") or []]
        local = (
            _rotation(box["rotation"]).T @ np.asarray(velocity, dtype=np.float64)
            if len(velocity) == 3
            else np.zeros(3)
        )
        objects.append(
            {
                "object_id": {"uuid": _object_uuid(box["instance_token"])},
                "existence_probability": 1.0,
                "classification": [
                    {"label": labels.get(box["instance_token"], 0), "probability": 1.0}
                ],
                "kinematics": {
                    "pose_with_covariance": {
                        "pose": {
                            "position": _xyz(box["translation"]),
                            "orientation": _quat(box["rotation"]),
                        },
                        "covariance": _NO_COVARIANCE,
                    },
                    "twist_with_covariance": {
                        "twist": {"linear": _xyz(local), "angular": _xyz((0, 0, 0))},
                        "covariance": _NO_COVARIANCE,
                    },
                    "acceleration_with_covariance": {"covariance": _NO_COVARIANCE},
                    "orientation_availability": _ORIENTATION_AVAILABLE,
                    "is_stationary": False,
                },
                "shape": {
                    "type": _BOUNDING_BOX,
                    "dimensions": _xyz((length, width, height)),
                },
            }
        )
    return {"header": _header(ns, MAP_FRAME), "objects": objects}


def _metadata_text(bag: _Bag, file_name: str) -> str:
    """rosbag2's ``metadata.yaml`` of the one file, as Humble writes it."""
    assert bag.first_ns is not None  # written only for a bag with a sample
    first = bag.first_ns
    duration = bag.last_ns - first
    total = sum(bag.counts.values())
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
                        "offered_qos_profiles": qos,
                    },
                    "message_count": bag.counts[topic],
                }
                for topic, (_, type_name, qos) in bag.topics.items()
            ],
            "compression_format": "",
            "compression_mode": "",
            "relative_file_paths": [file_name],
            "files": [
                {
                    "path": file_name,
                    "starting_time": {"nanoseconds_since_epoch": first},
                    "duration": {"nanoseconds": duration},
                    "message_count": total,
                }
            ],
        }
    }
    return yaml.safe_dump(info, sort_keys=False)
