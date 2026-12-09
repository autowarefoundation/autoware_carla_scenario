"""Recorded scenes to replay (:class:`~autoware_carla_scenario.ReplayTrafficAction`).

:func:`load_recording` reads a recorded scene's road users -- every one but
its ego -- from a T4Scene (``.t4scene.pb``, :mod:`.t4_scene`) or a T4 dataset
(a directory, :mod:`.t4_dataset`) into a :class:`Recording` of tracks in
Autoware's ``map`` frame.  numpy and the vendored T4Scene bindings alone: no
CARLA.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Union

from .recording import (
    KINDS,
    PEDESTRIAN,
    VEHICLE_KINDS,
    RecordedPose,
    RecordedTrack,
    Recording,
)
from .t4_dataset import load_t4_dataset
from .t4_scene import load_t4_scene

__all__ = [
    "FORMATS",
    "KINDS",
    "PEDESTRIAN",
    "VEHICLE_KINDS",
    "RecordedPose",
    "RecordedTrack",
    "Recording",
    "RecordingFormat",
    "load_recording",
    "load_t4_dataset",
    "load_t4_scene",
]

RecordingFormat = Literal["auto", "t4_scene", "t4_dataset"]
#: The formats :func:`load_recording` reads, ``auto`` first.
FORMATS: tuple[str, ...] = ("auto", "t4_scene", "t4_dataset")


def load_recording(
    path: Union[str, Path], format: RecordingFormat = "auto"
) -> Recording:
    """The road users of the recording at *path*.

    Args:
        path: A T4Scene file or a T4 dataset directory; a relative one is
            relative to the working directory.
        format: ``t4_scene`` or ``t4_dataset``; ``auto`` (default) reads a
            directory as a T4 dataset and a file as a T4Scene.

    Raises:
        ValueError: If *format* is none of :data:`FORMATS`, *path* does not
            exist, or it is not a recording of the format.
    """
    if format not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}, not {format!r}")
    where = Path(path)
    if not where.exists():
        raise ValueError(f"no recording at {str(where)!r}")
    if format == "t4_dataset" or (format == "auto" and where.is_dir()):
        return load_t4_dataset(where)
    if where.is_dir():
        raise ValueError(f"{where}: a T4Scene is a file, not a directory")
    return load_t4_scene(where)
