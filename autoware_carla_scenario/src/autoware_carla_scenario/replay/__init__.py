"""Recorded scenes to replay (:class:`~autoware_carla_scenario.ReplayTrafficAction`).

:func:`load_recording` reads a recorded scene's road users -- every one but
its ego -- from a T4Scene (``.t4scene.pb``, :mod:`.t4_scene`) or a T4 dataset
(a directory, :mod:`.t4_dataset`) into a :class:`Recording` of tracks in
Autoware's ``map`` frame.  Reading a recording uses NumPy and the T4Scene SDK without CARLA.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from .recording import (
    KINDS,
    PEDESTRIAN,
    VEHICLE_KINDS,
    RecordedPose,
    RecordedTrack,
    Recording,
)
from .place import EgoPath, PlaceClock
from .t4_dataset import load_t4_dataset
from .t4_scene import load_t4_scene

__all__ = [
    "KINDS",
    "PEDESTRIAN",
    "EgoPath",
    "PlaceClock",
    "VEHICLE_KINDS",
    "RecordedPose",
    "RecordedTrack",
    "Recording",
    "load_recording",
    "load_t4_dataset",
    "load_t4_scene",
]


def load_recording(path: Union[str, Path]) -> Recording:
    """The road users of the recording at *path*: a directory is read as a
    T4 dataset, a file as a T4Scene.

    Args:
        path: A T4Scene file or a T4 dataset directory; a leading ``~`` is
            the home directory, and a relative one is relative to the
            working directory.

    Raises:
        ValueError: If *path* does not exist, or it is not a recording.
    """
    where = Path(path).expanduser()
    if not where.exists():
        raise ValueError(f"no recording at {str(where)!r}")
    if where.is_dir():
        return load_t4_dataset(where)
    return load_t4_scene(where)
