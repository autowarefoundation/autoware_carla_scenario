"""Boxes in three dimensions as a sight line meets them.

What :mod:`~autoware_carla_scenario.conditions.composition.sight` works out
blind spots with: each road user's and prop's bounding box, turned as it
stands (yaw, pitch and roll), in CARLA's world.  Unlike the planar footprints
of :mod:`~autoware_carla_scenario.driver.actor_visibility`, a box here is as
high as it is: a driver sees a standing adult's head over a low car, and
nothing of a child behind it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["Point3", "SightBox"]

#: A point (or a direction) in three dimensions.
Point3 = tuple[float, float, float]

#: The shortest part of a sight line (as a fraction of it) inside a box that
#: cuts it: a line that only touches a corner or runs along a side is not cut.
_GRAZE = 1e-9


def _dot(a: Point3, b: Point3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _direction(vector: Union["carla.Vector3D", "carla.Location"]) -> Point3:
    return float(vector.x), float(vector.y), float(vector.z)


def _axes(rotation: "carla.Rotation") -> tuple[Point3, Point3, Point3]:
    """The forward, right and up directions of *rotation*, as Unreal turns an
    actor: a positive pitch lifts its nose.  Not the transform's own
    ``get_forward_vector()`` and the like, whose pitch the ``ue5-dev`` client
    turns the other way."""
    roll, pitch, yaw = (
        math.radians(float(angle))
        for angle in (rotation.roll, rotation.pitch, rotation.yaw)
    )
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cp * cy, cp * sy, sp),
        (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp),
        (-cr * sp * cy - sr * sy, sr * cy - cr * sp * sy, cr * cp),
    )


@dataclass(frozen=True)
class SightBox:
    """A box in CARLA's world: its centre, the unit directions of its length,
    width and height, and half its size along each."""

    centre: Point3
    axes: tuple[Point3, Point3, Point3]
    half: Point3

    @classmethod
    def of_actor(cls, actor: "carla.Actor") -> "SightBox":
        """*actor*'s bounding box where it stands: CARLA gives its centre in
        the actor's own frame, off its origin."""
        transform = actor.get_transform()
        axes = _axes(transform.rotation)
        box = actor.bounding_box
        centre = _along(_direction(transform.location), axes, _direction(box.location))
        return cls(centre, axes, _direction(box.extent))

    @classmethod
    def standing(
        cls,
        x: float,
        y: float,
        z: float,
        yaw_deg: float,
        length: float,
        width: float,
        height: float,
    ) -> "SightBox":
        """An upright box standing on the ground at CARLA ``(x, y, z)``,
        facing *yaw_deg*."""
        yaw = math.radians(yaw_deg)
        cos, sin = math.cos(yaw), math.sin(yaw)
        return cls(
            (x, y, z + height / 2.0),
            ((cos, sin, 0.0), (-sin, cos, 0.0), (0.0, 0.0, 1.0)),
            (length / 2.0, width / 2.0, height / 2.0),
        )

    def eye(self, height: float) -> Point3:
        """The point *height* metres above the middle of the box's bottom."""
        return _along(self.centre, self.axes, (0.0, 0.0, height - self.half[2]))

    def samples(self) -> list[Point3]:
        """The points that count for seeing the box: seen from above, its
        centre, corners and side middles, at half its height and at its top.
        Not at its bottom, where what stands on a road is seen under any box
        a hair above it."""
        length, width, height = self.half
        return [
            _along(self.centre, self.axes, (i * length, j * width, k * height))
            for k in (0.0, 1.0)
            for i in (0.0, -1.0, 1.0)
            for j in (0.0, -1.0, 1.0)
        ]

    def cuts(self, start: Point3, end: Point3) -> bool:
        """Whether the straight line from *start* to *end* passes through
        the box's interior."""
        offset = (
            start[0] - self.centre[0],
            start[1] - self.centre[1],
            start[2] - self.centre[2],
        )
        line = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
        low, high = 0.0, 1.0
        for axis, half in zip(self.axes, self.half):
            at = _dot(offset, axis)
            slope = _dot(line, axis)
            if abs(slope) < 1e-12:
                if abs(at) >= half:
                    return False
                continue
            one, other = (-half - at) / slope, (half - at) / slope
            low = max(low, min(one, other))
            high = min(high, max(one, other))
            if high - low <= _GRAZE:
                return False
        return True


def _along(origin: Point3, axes: Sequence[Point3], steps: Point3) -> Point3:
    """*origin* moved by *steps* along *axes*."""
    x, y, z = origin
    for axis, step in zip(axes, steps):
        x += axis[0] * step
        y += axis[1] * step
        z += axis[2] * step
    return x, y, z
