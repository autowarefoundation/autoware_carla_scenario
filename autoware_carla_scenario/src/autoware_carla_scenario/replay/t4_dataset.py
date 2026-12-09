"""A T4 dataset's road users as a :class:`~.recording.Recording`.

A T4 dataset (TIER IV's nuScenes-style format, docs/t4_dataset.md) keeps its
tables in ``annotation/*.json``: a ``sample`` per key frame, stamped in
microseconds, and a ``sample_annotation`` per road user and key frame -- its
box's centre ``translation`` and ``rotation`` (``w, x, y, z``) in the ``map``
frame and its ``size`` (``width, length, height``) -- tied to its road user
by an ``instance``, whose ``category`` names what it is.  Only those four
tables are read: a dataset needs no sensor data to be replayed.

The path is a dataset (``Run.t4``, holding versions ``0/``, ``1/``...: the
highest is read), one of its versions, or the ``annotation`` directory
itself.  A category is read by the words of its name, so both the
framework's (``car``, ``pedestrian``) and the dotted ones of recorded
datasets (``vehicle.car``, ``pedestrian.adult``, ``vehicle.bicycle``) are
known (:func:`kind_of_category`); one that names no road user
(``movable_object.barrier``, ``animal``) is left out.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .recording import Recording, frame_step, track_from_samples

__all__ = ["annotation_dir", "kind_of_category", "load_t4_dataset"]

logger = logging.getLogger(__name__)

#: The words of a category's name, in the order they are looked for, and the
#: kind each makes it: ``vehicle.bicycle`` is a bicycle, not a car.
_CATEGORY_WORDS: tuple[tuple[str, str], ...] = (
    ("pedestrian", "pedestrian"),
    ("bicycle", "bicycle"),
    ("motorcycle", "motorcycle"),
    ("motorbike", "motorcycle"),
    ("bus", "bus"),
    ("truck", "truck"),
    ("trailer", "truck"),
    ("car", "car"),
    ("van", "car"),
    ("taxi", "car"),
    ("vehicle", "car"),
)


def kind_of_category(name: str) -> Optional[str]:
    """The kind a T4 category's *name* is replayed as, or ``None`` for one
    that names no road user."""
    words = name.lower().replace("-", "_").split(".")
    for word, kind in _CATEGORY_WORDS:
        if word in words:
            return kind
    return None


def annotation_dir(path: Path) -> Path:
    """The ``annotation`` directory of the dataset, version or directory at
    *path*: the highest-numbered version's of a dataset.

    Raises:
        ValueError: If *path* holds none.
    """
    if (path / "sample_annotation.json").is_file():
        return path
    if (path / "annotation").is_dir():
        return path / "annotation"
    versions = sorted(
        (int(child.name), child)
        for child in path.iterdir()
        if child.is_dir() and child.name.isdigit() and (child / "annotation").is_dir()
    ) if path.is_dir() else []
    if not versions:
        raise ValueError(f"{path}: no T4 dataset (no annotation/ directory)")
    if len(versions) > 1:
        logger.info("%s: reading version %d of the dataset", path, versions[-1][0])
    return versions[-1][1] / "annotation"


def load_t4_dataset(path: Path) -> Recording:
    """The road users of the T4 dataset at *path*.

    Raises:
        ValueError: If *path* holds no dataset, or a table is not what the
            format says.
    """
    tables = annotation_dir(path)
    samples = _table(tables, "sample")
    annotations = _table(tables, "sample_annotation")
    instances = {row["token"]: row for row in _table(tables, "instance")}
    categories = {row["token"]: row for row in _table(tables, "category")}
    if not samples:
        raise ValueError(f"{tables}: the dataset has no sample")
    stamps = {row["token"]: int(row["timestamp"]) for row in samples}
    first_us = min(stamps.values())
    frame_times = np.array(
        sorted((us - first_us) * 1e-6 for us in stamps.values()), dtype=np.float64
    )

    gathered: dict[str, dict[str, Any]] = {}
    skipped: dict[str, int] = {}
    for row in annotations:
        stamp = stamps.get(row.get("sample_token", ""))
        instance = instances.get(row.get("instance_token", ""))
        if stamp is None or instance is None:
            _count(skipped, "boxes of no sample or instance", 1)
            continue
        category = categories.get(instance.get("category_token", ""))
        kind = None if category is None else kind_of_category(str(category["name"]))
        if kind is None:
            _count(skipped, "boxes that are no road user", 1)
            continue
        try:
            x, y, z = (float(v) for v in row["translation"])
            width, length, height = (float(v) for v in row["size"])
            w, qx, qy, qz = (float(v) for v in row["rotation"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{tables}: sample_annotation {row.get('token')!r}: {error}"
            ) from error
        got = gathered.setdefault(
            str(instance["token"]),
            {"kind": kind, "times": [], "centres": [], "yaws": [], "sizes": []},
        )
        got["times"].append((stamp - first_us) * 1e-6)
        got["centres"].append((x, y, z))
        got["yaws"].append(
            math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        )
        got["sizes"].append((length, width, height))
    for why, count in skipped.items():
        logger.info("%s: %d %s left out of the replay", tables, count, why)
    tracks = tuple(
        track_from_samples(
            token, got["kind"], got["times"], got["centres"], got["yaws"], got["sizes"]
        )
        for token, got in sorted(
            gathered.items(), key=lambda item: min(item[1]["times"])
        )
    )
    return Recording(
        tracks=tracks,
        duration_s=float(frame_times[-1]),
        step_s=frame_step(frame_times),
        source=str(tables.parent),
    )


def _count(skipped: dict[str, int], why: str, n: int) -> None:
    skipped[why] = skipped.get(why, 0) + n


def _table(tables: Path, name: str) -> list[dict[str, Any]]:
    path = tables / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"{tables}: no {name}.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, list) or not all(isinstance(r, dict) for r in loaded):
        raise ValueError(f"{path}: not a list of records")
    return loaded
