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
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, TypeVar

import numpy as np

from .recording import Recording, TrackSamples, frame_step, log_skipped, tracks_of

__all__ = ["annotation_dir", "category_words", "kind_of_category", "load_t4_dataset"]

logger = logging.getLogger(__name__)

_V = TypeVar("_V")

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


def category_words(name: str) -> list[str]:
    """The words of a T4 category's *name*, lower-cased (a ``-`` read as
    ``_``), as :func:`kind_of_category` and the MCAP bag's classes read them
    (#3928).

    They are split on anything but letters, digits and ``_``, not only on
    dots: T4 datasets name a bus ``vehicle.bus (bendy & rigid)``."""
    return re.split(r"[^a-z0-9_]+", name.lower().replace("-", "_"))


def kind_of_category(name: str) -> Optional[str]:
    """The kind a T4 category's *name* is replayed as, or ``None`` for one
    that names no road user; read by its words (:func:`category_words`)."""
    words = category_words(name)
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
    versions = (
        sorted(
            (int(child.name), child)
            for child in path.iterdir()
            if child.is_dir()
            and child.name.isdigit()
            and (child / "annotation").is_dir()
        )
        if path.is_dir()
        else []
    )
    if not versions:
        raise ValueError(f"{path}: no T4 dataset (no annotation/ directory)")
    if len(versions) > 1:
        logger.info("%s: reading version %d of the dataset", path, versions[-1][0])
    return versions[-1][1] / "annotation"


def _rows_by_token(
    tables: Path,
    name: str,
    value: Callable[[dict[str, Any]], _V],
    rows: Optional[list[dict[str, Any]]] = None,
) -> dict[str, _V]:
    """*value* of each row of the table *name* (*rows*, if read already), by
    its token.

    Raises:
        ValueError: Naming the table, for a row without a field *value*
            reads, or with one of another type (#3283).
    """
    by_token: dict[str, _V] = {}
    for row in _table(tables, name) if rows is None else rows:
        try:
            by_token[row["token"]] = value(row)
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            # OverflowError: int() of a timestamp json reads as Infinity.
            raise ValueError(
                f"{tables / name}.json: row {row.get('token')!r}: "
                f"{type(error).__name__}: {error}"
            ) from error
    return by_token


def load_t4_dataset(path: Path) -> Recording:
    """The road users of the T4 dataset at *path*.

    Raises:
        ValueError: If *path* holds no dataset, or a table is not what the
            format says.
    """
    tables = annotation_dir(path)
    samples = _table(tables, "sample")
    annotations = _table(tables, "sample_annotation")
    instances = _rows_by_token(tables, "instance", lambda row: row)
    kinds = _rows_by_token(
        tables, "category", lambda row: kind_of_category(str(row["name"]))
    )
    if not samples:
        raise ValueError(f"{tables}: the dataset has no sample")
    stamps = _rows_by_token(
        tables, "sample", lambda row: int(row["timestamp"]), samples
    )
    first_us = min(stamps.values())
    frame_times = np.array(
        sorted((us - first_us) * 1e-6 for us in stamps.values()), dtype=np.float64
    )

    gathered: dict[str, TrackSamples] = {}
    skipped: Counter[str] = Counter()
    for row in annotations:
        try:
            stamp = stamps.get(row.get("sample_token", ""))
            instance = instances.get(row.get("instance_token", ""))
            kind = (
                None
                if instance is None
                else kinds.get(instance.get("category_token", ""))
            )
        except TypeError as error:  # a token that is a list or a mapping
            raise ValueError(
                f"{tables}: sample_annotation {row.get('token')!r}: {error}"
            ) from error
        if stamp is None or instance is None:
            skipped["boxes of no sample or instance"] += 1
            continue
        if kind is None:
            skipped["boxes that are no road user"] += 1
            continue
        try:
            x, y, z = (float(v) for v in row["translation"])
            width, length, height = (float(v) for v in row["size"])
            w, qx, qy, qz = (float(v) for v in row["rotation"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{tables}: sample_annotation {row.get('token')!r}: {error}"
            ) from error
        # float() takes NaN and Infinity, which json reads (#4157).
        for name, values in (
            ("translation", (x, y, z)),
            ("size", (width, length, height)),
            ("rotation", (w, qx, qy, qz)),
        ):
            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    f"{tables / 'sample_annotation'}.json: row "
                    f"{row.get('token')!r}: {name} {list(values)} is not finite"
                )
        gathered.setdefault(str(instance["token"]), TrackSamples(kind)).add(
            (stamp - first_us) * 1e-6,
            (x, y, z),
            math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)),
            (length, width, height),
        )
    log_skipped(skipped, str(tables))
    tracks = tracks_of(gathered)
    return Recording(
        tracks=tracks,
        duration_s=float(frame_times[-1]),
        step_s=frame_step(frame_times),
        source=str(tables.parent),
    )


def _table(tables: Path, name: str) -> list[dict[str, Any]]:
    path = tables / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"{tables}: no {name}.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, list) or not all(isinstance(r, dict) for r in loaded):
        raise ValueError(f"{path}: not a list of records")
    return loaded
