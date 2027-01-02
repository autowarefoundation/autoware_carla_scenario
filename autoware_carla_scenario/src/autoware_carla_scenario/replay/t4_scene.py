"""A T4Scene's road users as a :class:`~.recording.Recording`.

A T4Scene (``.t4scene.pb``, docs/t4_scene.md) carries all non-ego road users as
the reference objects of its ``annotations``: on each row of the scene's time
grid, a batch of boxes, cylinders and polygons, each with a ``track_id``.
Its boxes and cylinders are read; a polygon has no box to stand a vehicle
in, and is left out.  Positions are in the scene's axes, which
``global_origin_3d`` (scene-to-``map``) puts in the ``map`` frame.

A row whose batch is not available, an object without a known track id or a
known public label, and a label no road user has (an animal, a hazard) are
left out, and how many were is logged.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
from google.protobuf.message import DecodeError
from t4scene.protobuf import common_pb2, t4_scene_pb2
from t4scene.protobuf.arrays import array_from_proto
from t4scene.taxonomy import PerceptionLabelV1

from .place import EgoPath
from .recording import Recording, TrackSamples, frame_step, log_skipped, tracks_of

__all__ = ["LABEL_KINDS", "load_t4_scene", "recording_of_scene"]

logger = logging.getLogger(__name__)

#: The public label catalog's ids (``perception-labels-v1``) of road users,
#: and the kind each is replayed as.  A vehicle of no subtype and a trailer
#: are a car and a truck.
LABEL_KINDS: dict[int, str] = {
    PerceptionLabelV1.VEHICLE.value: "car",
    PerceptionLabelV1.CAR.value: "car",
    PerceptionLabelV1.TRUCK.value: "truck",
    PerceptionLabelV1.BUS.value: "bus",
    PerceptionLabelV1.MOTORCYCLE.value: "motorcycle",
    PerceptionLabelV1.BICYCLE.value: "bicycle",
    PerceptionLabelV1.PEDESTRIAN.value: "pedestrian",
    PerceptionLabelV1.TRAILER.value: "truck",
}


def load_t4_scene(path: Path) -> Recording:
    """The road users of the T4Scene at *path* (``.t4scene.pb``).

    Raises:
        ValueError: If the file is no T4Scene, or its arrays are not the
            contract's.
    """
    try:
        scene = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
    except DecodeError as error:
        raise ValueError(f"{path}: not a T4Scene ({error})") from error
    return recording_of_scene(scene, str(path))


def recording_of_scene(scene: Any, source: str) -> Recording:
    """The road users of the ``T4Scene`` message *scene*."""
    grid = _numeric(scene.timestamps_ns, source, "timestamps_ns")
    if grid is None or grid.ndim != 1 or len(grid) == 0:
        raise ValueError(f"{source}: the scene has no timestamps_ns")
    first_ns = int(grid[0])
    rows = len(grid)
    grid_s = (np.asarray(grid, dtype=np.int64) - first_ns).astype(np.float64) * 1e-9
    rotation, translation = _origin(scene)
    yaw_origin = math.atan2(rotation[1, 0], rotation[0, 0])

    samples: dict[str, TrackSamples] = {}
    skipped: Counter[str] = Counter()
    if scene.HasField("annotations"):
        sequence = scene.annotations
        available = _numeric(sequence.available, source, "annotations.available")
        batch_ns = _numeric(sequence.timestamps_ns, source, "annotations.timestamps_ns")
        # One per row, as the box offsets are checked: numpy's IndexError
        # otherwise (#3191).
        for name, column in (("available", available), ("timestamps_ns", batch_ns)):
            if column is not None and column.shape != (rows,):
                raise ValueError(
                    f"{source}: annotations.{name} must have {rows} entries, "
                    f"not shape {column.shape}"
                )
        values = sequence.values
        for group, offsets_field in (
            ("boxes", "box_offsets"),
            ("cylinders", "cylinder_offsets"),
        ):
            if not values.HasField(group):
                continue
            offsets = _numeric(
                getattr(sequence, offsets_field), source, f"annotations.{offsets_field}"
            )
            if offsets is None or len(offsets) != rows + 1:
                raise ValueError(
                    f"{source}: annotations.{offsets_field} must have {rows + 1} "
                    "entries"
                )
            _read_group(
                getattr(values, group),
                f"annotations.values.{group}",
                np.asarray(offsets, dtype=np.int64),
                available,
                batch_ns,
                grid_s,
                first_ns,
                rotation,
                translation,
                yaw_origin,
                samples,
                skipped,
                source,
            )
        if values.HasField("polygons"):
            skipped["polygon objects"] += len(values.polygons.track_ids.values)
    log_skipped(skipped, source)
    tracks = tracks_of(samples)
    return Recording(
        tracks=tracks,
        duration_s=float(grid_s[-1]),
        step_s=frame_step(grid_s),
        source=source,
        ego=_ego_path(scene, source, grid_s, rotation, translation),
    )


def _ego_path(
    scene: Any,
    source: str,
    grid_s: npt.NDArray[np.float64],
    rotation: npt.NDArray[np.float64],
    translation: npt.NDArray[np.float64],
) -> Optional[EgoPath]:
    """The ego's drive, its box's centre on each row with a pose; ``None``
    where the scene has no poses for it or does not say where its box is.  Only
    a replay by place needs it, so it refuses nothing itself."""
    if not scene.HasField("ego") or not scene.ego.HasField("shape"):
        return None
    shape = scene.ego.shape
    poses = _numeric(scene.ego.poses_3d, source, "ego.poses_3d")
    if (
        poses is None
        or poses.shape != (len(grid_s), 4, 4)
        or not shape.HasField("length")
        or not shape.HasField("base_link_to_front")
    ):
        return None
    # A pose is base_link's, on the rear axle.
    ahead = float(shape.base_link_to_front) - float(shape.length) / 2.0
    filled = np.ma.filled(poses.astype(np.float64), np.nan)
    forward = filled[:, :3, 0] @ rotation.T
    places = filled[:, :3, 3] @ rotation.T + translation + ahead * forward
    known = np.isfinite(places).all(axis=1) & np.isfinite(forward).all(axis=1)
    if not known.any() or not bool(np.all(np.diff(grid_s) > 0.0)):
        return None
    return EgoPath(
        times_s=grid_s[known],
        places=places[known, :2],
        yaws=np.arctan2(forward[known, 1], forward[known, 0]),
    )


def _read_group(
    group: Any,
    name: str,
    offsets: npt.NDArray[np.int64],
    available: Optional[np.ma.MaskedArray],
    batch_ns: Optional[np.ma.MaskedArray],
    grid_s: npt.NDArray[np.float64],
    first_ns: int,
    rotation: npt.NDArray[np.float64],
    translation: npt.NDArray[np.float64],
    yaw_origin: float,
    samples: dict[str, TrackSamples],
    skipped: Counter[str],
    source: str,
) -> None:
    """Gather the objects of one geometry *group* into *samples*."""
    positions = _required(group.positions, source, f"{name}.positions", 3)
    count = len(positions)
    headings = _required(group.headings, source, f"{name}.headings", 1)
    labels = _numeric(group.labels, source, f"{name}.labels")
    dimensions = _numeric(group.dimensions, source, f"{name}.dimensions")
    track_ids = list(group.track_ids.values)
    if len(headings) != count or len(track_ids) != count:
        raise ValueError(f"{source}: {name} has columns of different lengths")
    if labels is None or len(labels) != count:
        raise ValueError(f"{source}: {name}.labels must have {count} entries")
    if dimensions is None or dimensions.shape != (count, 3):
        raise ValueError(f"{source}: {name}.dimensions must be [{count}, 3]")
    if int(offsets[-1]) != count:
        raise ValueError(f"{source}: {name}'s offsets end at {int(offsets[-1])}")
    # With the end at *count*, this bounds every index: a list takes a
    # negative one, and a decreasing pair moves objects to another row (#3282).
    # Compared, not subtracted: np.diff wraps around past int64.
    if int(offsets[0]) != 0 or bool(np.any(offsets[1:] < offsets[:-1])):
        raise ValueError(f"{source}: {name}'s offsets must start at 0 and not decrease")
    # np.asarray: numpy 2.4's stubs type ndarray.any(axis=...) as
    # `np.bool | NDArray[np.bool]`, which cannot be indexed (#3956).
    position_mask = np.asarray(np.ma.getmaskarray(positions).any(axis=1))
    centres = np.ma.getdata(positions).astype(np.float64) @ rotation.T + translation
    for row in range(len(grid_s)):
        start, stop = int(offsets[row]), int(offsets[row + 1])
        if start == stop:
            continue
        if available is not None and (
            np.ma.is_masked(available[row]) or not bool(available[row])
        ):
            skipped["objects of unavailable batches"] += stop - start
            continue
        t = float(grid_s[row])
        if batch_ns is not None and not np.ma.is_masked(batch_ns[row]):
            t = (int(batch_ns[row]) - first_ns) * 1e-9
        for k in range(start, stop):
            if not track_ids[k].HasField("value") or not track_ids[k].value:
                skipped["objects without a track id"] += 1
                continue
            if np.ma.is_masked(labels[k]):
                skipped["objects without a label"] += 1
                continue
            kind = LABEL_KINDS.get(int(labels[k]))
            if kind is None:
                skipped["objects that are no road user"] += 1
                continue
            if np.ma.is_masked(headings[k]) or np.ma.is_masked(dimensions[k]):
                skipped["objects without a heading or a size"] += 1
                continue
            if bool(position_mask[k]):
                skipped["objects without a position"] += 1
                continue
            width, length, height = (float(v) for v in dimensions[k])
            cx, cy, cz = (float(v) for v in centres[k])
            # Only a masked value is left out; an unmasked NaN or inf would
            # be replayed (#4157).  The centre is in the map frame, so an
            # origin that is not finite is caught here too.
            for column, values in (
                ("positions", (cx, cy, cz)),
                ("headings", (float(headings[k]) + yaw_origin,)),
                ("dimensions", (width, length, height)),
            ):
                if not all(math.isfinite(v) for v in values):
                    raise ValueError(
                        f"{source}: {name}.{column}[{k}] "
                        f"(track {track_ids[k].value!r}) is not finite"
                    )
            samples.setdefault(track_ids[k].value, TrackSamples(kind)).add(
                t,
                (cx, cy, cz),
                float(headings[k]) + yaw_origin,
                (length, width, height),
            )


def _origin(scene: Any) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The scene-to-``map`` rotation and translation; identity when unset."""
    if not scene.HasField("global_origin_3d"):
        return np.eye(3), np.zeros(3)
    origin = scene.global_origin_3d
    m = origin.rotation
    rotation = np.array(
        [
            [m.m00, m.m01, m.m02],
            [m.m10, m.m11, m.m12],
            [m.m20, m.m21, m.m22],
        ],
        dtype=np.float64,
    )
    v = origin.translation
    return rotation, np.array([v.x, v.y, v.z], dtype=np.float64)


def _required(array: Any, source: str, name: str, width: int) -> np.ma.MaskedArray:
    values = _numeric(array, source, name)
    if values is None:
        raise ValueError(f"{source}: {name} is missing")
    if width > 1 and (values.ndim != 2 or values.shape[1] != width):
        raise ValueError(f"{source}: {name} must be [N, {width}]")
    if width == 1 and values.ndim != 1:
        raise ValueError(f"{source}: {name} must be [N]")
    return values


def _numeric(
    array: common_pb2.NumericArray, source: str, name: str
) -> Optional[np.ma.MaskedArray]:
    """The ``NumericArray`` *array* as a masked numpy array; ``None`` when it
    is absent (its dtype unset)."""
    if array.dtype == 0:
        return None
    try:
        return np.ma.asarray(array_from_proto(array))
    except ValueError as error:
        raise ValueError(f"{source}: {name}: {error}") from error
