"""A pedestrian's static postures: lying, sitting, crouching (#3577).

A posture is data, not code: the bundled table (:data:`POSTURE_TABLE`,
``postures.yaml`` next to this module) names each one and gives some of the
walker's bones (:data:`~autoware_carla_scenario.pedestrian.skeleton.CARLA_BONES`)
a direction as two angles, ``[pitch, yaw]`` in degrees in the walker's own
frame (:func:`bone_direction`).  A :class:`Posture` is that, as the one frame
of bone directions
:class:`~autoware_carla_scenario.pedestrian.skeleton.WalkerRetarget` poses a
walker after -- the frame a SOMA motion's is
(:meth:`~autoware_carla_scenario.pedestrian.soma.SomaMotion.frame`) -- so it is
shown the way a motion is, through ``Walker.set_bones()``, the body lowered
onto the ground.  ``HoldPostureAction`` holds one.

:data:`STANDING` is the walker's own animation, in no table: a pedestrian
standing holds nothing.  It imports neither CARLA nor numpy, so the scenario
document's validator can read the table.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Union

import yaml

from ..number_settings import is_finite
from ..value_text import shown
from .bones import CARLA_BONES, Vector

__all__ = [
    "POSTURE_TABLE",
    "POSTURE_TABLE_VERSION",
    "STANDING",
    "Posture",
    "bone_direction",
    "get_posture",
    "posture_names",
    "postures",
    "read_postures",
]

#: The posture that is the walker's own animation: what a pedestrian does
#: unless it is given another, and in no table.
STANDING = "standing"

#: The bundled posture table.
POSTURE_TABLE: Path = Path(__file__).resolve().parent / "postures.yaml"

#: The table format :func:`read_postures` reads.
POSTURE_TABLE_VERSION = 1

#: The SOMA joint each CARLA bone follows: the key of its direction in a frame.
_JOINTS: dict[str, str] = {bone.name: bone.joint for bone in CARLA_BONES}

_NAME = re.compile(r"[a-z][a-z0-9_]*")


def bone_direction(pitch_deg: float, yaw_deg: float) -> Vector:
    """The unit direction, in the body frame (forward, right, up), *pitch_deg*
    above the horizontal and *yaw_deg* from forward towards the right."""
    pitch, yaw = math.radians(pitch_deg), math.radians(yaw_deg)
    return (
        math.cos(pitch) * math.cos(yaw),
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
    )


@dataclass(frozen=True)
class Posture:
    """One posture of a table: a motion of one frame, held.

    Attributes:
        name: The posture's name (``lying_supine``).
        description: What it looks like.
        bones: ``(bone, pitch, yaw)`` of each bone it sets: a CARLA bone
            (``crl_*``) and its direction's angles in degrees
            (:func:`bone_direction`).  The bones it leaves out keep their
            place relative to their parents.
        fps: Its frame rate, as a motion's: its one frame is shown every
            tick, whatever the rate.
    """

    name: str
    description: str
    bones: tuple[tuple[str, float, float], ...]
    fps: float = 1.0

    @property
    def frame_count(self) -> int:
        """One: a posture is held, not played."""
        return 1

    def frame(self, index: int = 0) -> dict[str, Vector]:
        """The posture's bone directions, by the SOMA joint each bone follows
        (:meth:`~autoware_carla_scenario.pedestrian.skeleton.WalkerRetarget.pose`);
        the same for every *index*."""
        del index
        return {
            _JOINTS[bone]: bone_direction(pitch, yaw) for bone, pitch, yaw in self.bones
        }


def read_postures(path: Union[str, Path]) -> dict[str, Posture]:
    """The postures of the table at *path*, by name, in the table's order.

    Raises:
        FileNotFoundError: If there is no file at *path*.
        ValueError: If the table is not one of :data:`POSTURE_TABLE_VERSION`,
            or a posture's name, a bone or an angle is not one it may hold
            (:func:`_posture`).
    """
    file = Path(path)
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"{file}: a posture table is a mapping")
    version = data.get("version")
    if isinstance(version, bool) or version != POSTURE_TABLE_VERSION:
        raise ValueError(
            f"{file}: version must be {POSTURE_TABLE_VERSION}, not {shown(version)}"
        )
    table = data.get("postures")
    if not isinstance(table, Mapping) or not table:
        raise ValueError(f"{file}: postures must map each posture's name to it")
    return {
        str(name): _posture(f"{file}: posture {name!r}", name, entry)
        for name, entry in table.items()
    }


def _posture(where: str, name: Any, entry: Any) -> Posture:
    """The posture *name* of a table, from its *entry*.

    Raises:
        ValueError: If *name* is not lower_snake_case or is :data:`STANDING`
            (the animation's own), *entry* has no ``bones`` mapping each of
            some bones of ``CARLA_BONES`` to ``[pitch, yaw]``, or an angle is
            not finite, the pitch within -90 to 90 or the yaw within -180 to
            180 degrees.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"{where}: a posture's name is lower_snake_case")
    if name == STANDING:
        raise ValueError(
            f"{where}: {STANDING!r} is the walker's own animation, in no table"
        )
    if not isinstance(entry, Mapping):
        raise ValueError(f"{where}: a posture is a mapping with its bones")
    description = entry.get("description", "")
    if not isinstance(description, str):
        raise ValueError(f"{where}: description must be text")
    bones = entry.get("bones")
    if not isinstance(bones, Mapping) or not bones:
        raise ValueError(f"{where}: bones must map each bone it sets to [pitch, yaw]")
    angles: list[tuple[str, float, float]] = []
    for bone, value in bones.items():
        if bone not in _JOINTS:
            raise ValueError(
                f"{where}: {bone!r} is no bone a posture sets; one of "
                f"{', '.join(_JOINTS)}"
            )
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not is_finite(v)
                for v in value
            )
        ):
            raise ValueError(
                f"{where}: {bone} must be [pitch, yaw], two finite numbers of "
                f"degrees, not {shown(value)}"
            )
        pitch, yaw = float(value[0]), float(value[1])
        if not -90.0 <= pitch <= 90.0:
            raise ValueError(
                f"{where}: {bone}'s pitch must be within -90 and 90 degrees, "
                f"not {shown(value[0])}"
            )
        if not -180.0 <= yaw <= 180.0:
            raise ValueError(
                f"{where}: {bone}'s yaw must be within -180 and 180 degrees, "
                f"not {shown(value[1])}"
            )
        angles.append((str(bone), pitch, yaw))
    return Posture(name=name, description=description.strip(), bones=tuple(angles))


@functools.cache
def postures() -> Mapping[str, Posture]:
    """The bundled table's postures (:data:`POSTURE_TABLE`), read once; a
    read-only view, so no caller changes what the others read."""
    return MappingProxyType(read_postures(POSTURE_TABLE))


def posture_names() -> tuple[str, ...]:
    """Every posture a pedestrian may hold: :data:`STANDING` first, then the
    bundled table's, in its order."""
    return (STANDING, *postures())


def get_posture(name: str) -> Posture:
    """The bundled table's posture *name*.

    Raises:
        ValueError: If the table has none of that name (:data:`STANDING`
            included: it is the animation's own, which nothing holds).
    """
    table = postures()
    if isinstance(name, str) and name in table:
        return table[name]
    if name == STANDING:
        raise ValueError(
            f"{STANDING!r} is the walker's own animation: there is no posture "
            "to hold"
        )
    raise ValueError(f"No posture {shown(name)}: one of {', '.join(posture_names())}")
